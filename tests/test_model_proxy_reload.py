from __future__ import annotations

import asyncio
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import httpx
import yaml
from fastapi import FastAPI
from starlette.requests import ClientDisconnect

SOURCE = Path(os.environ.get('MODEL_PROXY_TEST_SOURCE', str(Path(__file__).resolve().parents[1] / 'model_proxy.py'))).resolve()
spec = importlib.util.spec_from_file_location('proxy_under_test', SOURCE)
proxy = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = proxy
# Import must work without any YAML present in the working directory.
spec.loader.exec_module(proxy)
RealAsyncClient = httpx.AsyncClient


def config(*, token='old-token', cache=True, upstream='old', ttl=3600):
    return {
        'default_upstream': upstream,
        'upstreams': {upstream: {'base_url': f'https://{upstream}.invalid/v1', 'api_key': f'{upstream}-key'}},
        'models': {'virtual': {'upstream': upstream, 'model': f'{upstream}-target'}},
        'auth': {'api_key': token},
        'model_cache': {'enabled': cache, 'ttl_seconds': ttl, 'request_timeout_seconds': 0.2},
        'config_watch': {'enabled': True, 'interval_seconds': 0.01, 'settle_seconds': 0.035},
    }


async def until(predicate, timeout=2):
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.005)


class TrackingStream(httpx.AsyncByteStream):
    def __init__(self, *, chunks=(b'{"ok":true}',), error=None, blocked=False):
        self.chunks = chunks
        self.error = error
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        if not blocked:
            self.release.set()
        self.closed = False

    async def __aiter__(self):
        self.started.set()
        await self.release.wait()
        for chunk in self.chunks:
            yield chunk
        if self.error:
            raise self.error('upstream body failed')

    async def aclose(self):
        await asyncio.sleep(0.001)
        self.closed = True


class ReloadTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'config.yaml'
        self.write(config())
        self.calls = []
        self.blocked = {}
        self.fail_hosts = set()
        self.bad_payload_hosts = set()
        self.cancelled = []
        self.model_ids_by_host = {}
        self.catalog_payloads = {}
        self.post_statuses = {}
        self.post_errors = {}
        self.post_streams = {}
        self.upstream_clients = []
        self.env_patch = patch.dict(os.environ, {'MODEL_MAPPER_CONFIG': str(self.path)})
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)
        self.client_patch = patch.object(proxy.httpx, 'AsyncClient', self.upstream_client)
        self.client_patch.start()
        self.addCleanup(self.client_patch.stop)
        self.application = FastAPI(lifespan=proxy.lifespan)
        self.application.include_router(proxy.app.router)

    def write(self, cfg):
        self.path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')

    def upstream_client(self, *args, **kwargs):
        client = RealAsyncClient(*args, transport=httpx.MockTransport(self.handle), **kwargs)
        self.upstream_clients.append(client)
        return client

    async def handle(self, request):
        self.calls.append(request)
        if request.url.path.endswith('/models'):
            if gate := self.blocked.get(request.url.host):
                try:
                    await gate.wait()
                except asyncio.CancelledError:
                    self.cancelled.append(request.url.host)
                    raise
            if request.url.host in self.fail_hosts:
                return httpx.Response(503, json={'error': 'offline'})
            if request.url.host in self.bad_payload_hosts:
                return httpx.Response(200, json=[])
            if request.url.host in self.catalog_payloads:
                return httpx.Response(200, json=self.catalog_payloads[request.url.host])
            ids = self.model_ids_by_host.get(request.url.host, [f'{request.url.host}-model'])
            return httpx.Response(200, json={'data': [{'id': model_id} for model_id in ids]})
        if error := self.post_errors.get(request.url.host):
            raise error('upstream failed', request=request)
        body = json.loads(request.content)
        result = {'host': request.url.host, 'model': body['model'], 'key': request.headers['authorization']}
        return httpx.Response(
            self.post_statuses.get(request.url.host, 200),
            headers={'content-type': 'application/json', 'retry-after': '17'},
            stream=self.post_streams.get(request.url.host, httpx.ByteStream(json.dumps(result).encode())),
        )

    def client(self):
        return RealAsyncClient(transport=httpx.ASGITransport(app=self.application), base_url='http://test')

    def two_upstreams(self, *, preferred='old'):
        cfg = config()
        cfg['upstreams']['new'] = {'base_url': 'https://new.invalid/v1', 'api_key': 'new-key'}
        cfg['default_upstream'] = preferred
        self.write(cfg)
        self.model_ids_by_host = {'old.invalid': ['shared'], 'new.invalid': ['shared']}
        return cfg

    def posts(self):
        return [r for r in self.calls if r.method == 'POST']

    async def direct_stream_response(self):
        scope = {
            'type': 'http', 'asgi': {'version': '3.0', 'spec_version': '2.4'},
            'method': 'POST', 'path': '/v1/responses', 'raw_path': b'/v1/responses',
            'query_string': b'', 'scheme': 'http', 'server': ('test', 80),
            'client': ('client', 1), 'headers': [(b'authorization', b'Bearer old-token')],
            'app': self.application,
        }
        async def receive():
            return {'type': 'http.request', 'body': b'{"model":"virtual","stream":true}', 'more_body': False}
        request = proxy.Request(scope, receive)
        await proxy.require_auth(request)
        response = await proxy.proxy_endpoint(request, 'responses')
        return response, scope, receive

    async def test_cold_start_incomplete_preferred_catalog_does_not_reroute(self):
        self.two_upstreams()
        self.fail_hosts.add('old.invalid')
        async with proxy.lifespan(self.application):
            await self.application.state.runtime.cache_ready.wait()
            async with self.client() as client:
                headers = {'authorization': 'Bearer old-token'}
                response = await client.post('/v1/responses', headers=headers, json={'model': 'shared'})
                self.assertEqual(response.status_code, 503)
                self.assertEqual(self.posts(), [])
                listing = (await client.get('/v1/models', headers=headers)).json()['data']
                self.assertNotIn('shared', {item['id'] for item in listing})
                self.assertIn('new/shared', {item['id'] for item in listing})
                selected = await client.post('/v1/responses', headers=headers, json={'model': 'new/shared'})
                self.assertEqual(selected.json()['host'], 'new.invalid')

    async def test_qualified_selection_survives_loss_of_its_catalog(self):
        self.two_upstreams(preferred='new')
        self.fail_hosts.add('old.invalid')
        async with proxy.lifespan(self.application):
            await self.application.state.runtime.cache_ready.wait()
            async with self.client() as client:
                response = await client.post('/v1/responses', headers={'authorization': 'Bearer old-token'}, json={'model': 'old/shared'})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()['host'], 'old.invalid')
                self.assertEqual(response.json()['model'], 'shared')
                self.assertEqual([r.url.host for r in self.posts()], ['old.invalid'])

    async def test_successful_empty_catalog_does_not_reassign_a_known_model(self):
        self.two_upstreams()
        async with proxy.lifespan(self.application):
            state = self.application.state.runtime
            await state.cache_ready.wait()
            self.model_ids_by_host['old.invalid'] = []
            await proxy.refresh_upstream_models(state)
            async with self.client() as client:
                headers = {'authorization': 'Bearer old-token'}
                response = await client.post('/v1/responses', headers=headers, json={'model': 'shared'})
                self.assertEqual(response.status_code, 404)
                self.assertEqual(self.posts(), [])
                listing = (await client.get('/v1/models', headers=headers)).json()['data']
                self.assertNotIn('shared', {item['id'] for item in listing})
                self.assertIn('new/shared', {item['id'] for item in listing})
                selected = await client.post('/v1/responses', headers=headers, json={'model': 'new/shared'})
                self.assertEqual(selected.json()['host'], 'new.invalid')
                pinned = await client.post('/v1/responses', headers=headers, json={'model': 'old/shared'})
                self.assertEqual(pinned.json()['host'], 'old.invalid')

    async def test_config_reload_during_outage_keeps_ownership_but_not_active_cache(self):
        cfg = self.two_upstreams()
        async with proxy.lifespan(self.application):
            old = self.application.state.runtime
            await old.cache_ready.wait()
            self.fail_hosts.add('old.invalid')
            cfg['auth']['api_key'] = 'new-token'
            self.write(cfg)
            await until(lambda: self.application.state.runtime is not old)
            new = self.application.state.runtime
            await new.cache_ready.wait()
            self.assertNotIn('old', new.upstream_models)
            async with self.client() as client:
                response = await client.post('/v1/responses', headers={'authorization': 'Bearer new-token'}, json={'model': 'shared'})
                self.assertEqual(response.status_code, 503)
                self.assertEqual(self.posts(), [])

    async def test_periodic_catalog_failure_keeps_original_destination(self):
        self.two_upstreams()
        async with proxy.lifespan(self.application):
            state = self.application.state.runtime
            await state.cache_ready.wait()
            self.fail_hosts.add('old.invalid')
            await proxy.refresh_upstream_models(state)
            self.assertEqual(proxy.resolve_model('shared', state), ('old', 'shared', 'owner'))
            self.post_errors['old.invalid'] = httpx.ConnectError
            async with self.client() as client:
                response = await client.post('/v1/responses', headers={'authorization': 'Bearer old-token'}, json={'model': 'shared'})
                self.assertEqual(response.status_code, 502)
                self.assertEqual([r.url.host for r in self.posts()], ['old.invalid'])

    async def test_post_errors_never_retry_another_upstream(self):
        self.two_upstreams()
        async with proxy.lifespan(self.application):
            await self.application.state.runtime.cache_ready.wait()
            async with self.client() as client:
                for error, expected in ((httpx.ConnectError, 502), (httpx.ReadTimeout, 504), (httpx.ConnectTimeout, 504)):
                    with self.subTest(error=error.__name__):
                        self.calls.clear()
                        self.post_errors['old.invalid'] = error
                        response = await client.post('/v1/responses', headers={'authorization': 'Bearer old-token'}, json={'model': 'shared'})
                        self.assertEqual(response.status_code, expected)
                        self.assertEqual([r.url.host for r in self.posts()], ['old.invalid'])
                        self.assertTrue(self.upstream_clients[-1].is_closed)

    async def test_upstream_error_statuses_are_forwarded_without_failover(self):
        self.two_upstreams()
        async with proxy.lifespan(self.application):
            await self.application.state.runtime.cache_ready.wait()
            async with self.client() as client:
                for status in (401, 403, 404, 429, 500, 502, 503, 504):
                    with self.subTest(status=status):
                        self.calls.clear()
                        self.post_statuses['old.invalid'] = status
                        response = await client.post('/v1/responses', headers={'authorization': 'Bearer old-token'}, json={'model': 'shared'})
                        self.assertEqual(response.status_code, status)
                        self.assertEqual(response.headers['retry-after'], '17')
                        self.assertEqual([r.url.host for r in self.posts()], ['old.invalid'])

    async def test_malformed_catalog_is_not_treated_as_a_successful_removal(self):
        self.two_upstreams()
        async with proxy.lifespan(self.application):
            state = self.application.state.runtime
            await state.cache_ready.wait()
            for payload in ({}, {'error': 'offline'}, {'data': [{'name': 'shared'}]}, {'data': [{'id': ''}]}, {'data': ['shared']}):
                with self.subTest(payload=payload):
                    self.catalog_payloads['old.invalid'] = payload
                    await proxy.refresh_upstream_models(state)
                    self.assertEqual(proxy.resolve_model('shared', state), ('old', 'shared', 'owner'))
                    self.assertEqual(state.upstream_models['old'], [proxy.model_object('shared', 'old')])

    async def test_unknown_bare_and_unknown_provider_do_not_fall_back_to_default(self):
        self.two_upstreams()
        async with proxy.lifespan(self.application):
            await self.application.state.runtime.cache_ready.wait()
            async with self.client() as client:
                for model in ('typo-model', 'removed-provider/shared'):
                    response = await client.post('/v1/responses', headers={'authorization': 'Bearer old-token'}, json={'model': model})
                    self.assertEqual(response.status_code, 404)
                self.assertEqual(self.posts(), [])

    async def test_later_native_id_cannot_hijack_a_published_provider_selector(self):
        self.two_upstreams(preferred='new')
        async with proxy.lifespan(self.application):
            state = self.application.state.runtime
            await state.cache_ready.wait()
            self.assertEqual(proxy.resolve_model('old/shared', state), ('old', 'shared', 'qualified'))
            self.model_ids_by_host['new.invalid'].append('old/shared')
            await proxy.refresh_upstream_models(state)
            self.assertEqual(proxy.resolve_model('old/shared', state), ('old', 'shared', 'qualified'))
            self.assertEqual(proxy.resolve_model('new/old/shared', state), ('new', 'old/shared', 'qualified'))

    async def test_invalid_json_shapes_and_stream_values_return_400_without_upstream_calls(self):
        async with proxy.lifespan(self.application):
            await self.application.state.runtime.cache_ready.wait()
            async with self.client() as client:
                invalid = (b'[]', b'null', b'42', b'"text"', b'\xff', b'{"model":"virtual","temperature":NaN}', b'{"model":"virtual","temperature":1e999}', b'{"model":"virtual","stream":"false"}')
                for body in invalid:
                    with self.subTest(body=body):
                        response = await client.post('/v1/responses', headers={'authorization': 'Bearer old-token', 'content-type': 'application/json'}, content=body)
                        self.assertEqual(response.status_code, 400)
                self.assertEqual(self.posts(), [])

    async def test_nonstream_body_failure_closes_resources_without_rerouting(self):
        self.two_upstreams()
        stream = TrackingStream(chunks=(b'partial',), error=httpx.ReadError)
        self.post_streams['old.invalid'] = stream
        async with proxy.lifespan(self.application):
            await self.application.state.runtime.cache_ready.wait()
            async with self.client() as client:
                response = await client.post('/v1/responses', headers={'authorization': 'Bearer old-token'}, json={'model': 'shared'})
                self.assertEqual(response.status_code, 502)
                self.assertTrue(stream.closed)
                self.assertTrue(self.upstream_clients[-1].is_closed)
                self.assertEqual([r.url.host for r in self.posts()], ['old.invalid'])

    async def test_nonstream_read_timeout_returns_504_and_closes_resources(self):
        stream = TrackingStream(error=httpx.ReadTimeout)
        self.post_streams['old.invalid'] = stream
        async with proxy.lifespan(self.application):
            async with self.client() as client:
                response = await client.post('/v1/responses', headers={'authorization': 'Bearer old-token'}, json={'model': 'virtual'})
                self.assertEqual(response.status_code, 504)
                self.assertTrue(stream.closed)
                self.assertTrue(self.upstream_clients[-1].is_closed)

    async def test_cancelled_nonstream_request_closes_resources(self):
        stream = TrackingStream(blocked=True)
        self.post_streams['old.invalid'] = stream
        async with proxy.lifespan(self.application):
            async with self.client() as client:
                request = asyncio.create_task(client.post('/v1/responses', headers={'authorization': 'Bearer old-token'}, json={'model': 'virtual'}))
                await asyncio.wait_for(stream.started.wait(), 1)
                request.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await request
                self.assertTrue(stream.closed)
                self.assertTrue(self.upstream_clients[-1].is_closed)

    async def test_stream_cleanup_when_asgi_fails_before_generator_starts(self):
        stream = TrackingStream()
        self.post_streams['old.invalid'] = stream
        async with proxy.lifespan(self.application):
            response, scope, receive = await self.direct_stream_response()
            async def send(message):
                raise OSError('client disconnected before response headers')
            with self.assertRaises(ClientDisconnect):
                await response(scope, receive, send)
            self.assertFalse(stream.started.is_set())
            self.assertTrue(stream.closed)
            self.assertTrue(self.upstream_clients[-1].is_closed)

    async def test_partial_stream_error_is_not_replayed_on_another_upstream(self):
        self.two_upstreams()
        stream = TrackingStream(chunks=(b'data: first\n\n',), error=httpx.ReadError)
        self.post_streams['old.invalid'] = stream
        async with proxy.lifespan(self.application):
            response, scope, receive = await self.direct_stream_response()
            messages = []
            async def send(message):
                messages.append(message)
            with self.assertRaises(httpx.ReadError):
                await response(scope, receive, send)
            self.assertTrue(any(message.get('body') == b'data: first\n\n' for message in messages))
            self.assertTrue(stream.closed)
            self.assertTrue(self.upstream_clients[-1].is_closed)
            self.assertEqual([r.url.host for r in self.posts()], ['old.invalid'])

    async def test_removed_provider_selector_returns_error_instead_of_default(self):
        cfg = self.two_upstreams(preferred='new')
        async with proxy.lifespan(self.application):
            old = self.application.state.runtime
            await old.cache_ready.wait()
            del cfg['upstreams']['old']
            cfg['models'] = {}
            self.write(cfg)
            await until(lambda: self.application.state.runtime is not old)
            await self.application.state.runtime.cache_ready.wait()
            async with self.client() as client:
                response = await client.post('/v1/responses', headers={'authorization': 'Bearer old-token'}, json={'model': 'old/shared'})
                self.assertEqual(response.status_code, 404)
                self.assertEqual(self.posts(), [])

    async def test_stream_cleanup_under_asgi_disconnect_cancellation(self):
        stream = TrackingStream(blocked=True)
        self.post_streams['old.invalid'] = stream
        async with proxy.lifespan(self.application):
            response, scope, receive = await self.direct_stream_response()
            scope['asgi']['spec_version'] = '2.0'
            async def disconnected():
                return {'type': 'http.disconnect'}
            async def send(message):
                await asyncio.sleep(0)
            await response(scope, disconnected, send)
            self.assertTrue(stream.closed)
            self.assertTrue(self.upstream_clients[-1].is_closed)

    async def test_discovery_total_deadline_prevents_waiters_from_hanging(self):
        cfg = self.two_upstreams()
        cfg['model_cache']['request_timeout_seconds'] = 0.025
        self.write(cfg)
        self.blocked['old.invalid'] = asyncio.Event()
        async with proxy.lifespan(self.application):
            await asyncio.wait_for(self.application.state.runtime.cache_ready.wait(), 0.3)
            async with self.client() as client:
                response = await client.post('/v1/responses', headers={'authorization': 'Bearer old-token'}, json={'model': 'shared'})
                self.assertEqual(response.status_code, 503)
                self.assertEqual(self.posts(), [])

    async def test_duplicate_model_listing_matches_all_proxy_endpoints(self):
        changed = config()
        changed['upstreams']['new'] = {'base_url': 'https://new.invalid/v1', 'api_key': 'new-key'}
        changed['default_upstream'] = 'new'
        self.write(changed)
        self.model_ids_by_host = {'old.invalid': ['shared', 'old-only'], 'new.invalid': ['shared', 'new-only']}
        async with proxy.lifespan(self.application):
            await self.application.state.runtime.cache_ready.wait()
            async with self.client() as client:
                headers = {'authorization': 'Bearer old-token'}
                response = await client.get('/v1/models', headers=headers)
                rows = response.json()['data']
                listing = {item['id']: item['owned_by'] for item in rows}
                self.assertEqual(len(listing), len(rows))
                self.assertEqual(listing['shared'], 'new')
                self.assertEqual(listing['new/shared'], 'new')
                self.assertEqual(listing['old/shared'], 'old')
                for endpoint in ('chat/completions', 'responses', 'messages', 'messages/count_tokens'):
                    for requested, expected in (('shared', 'new'), ('new/shared', 'new'), ('old/shared', 'old')):
                        with self.subTest(endpoint=endpoint, model=requested):
                            forwarded = await client.post(f'/v1/{endpoint}', headers=headers, json={'model': requested})
                            self.assertEqual(forwarded.status_code, 200)
                            self.assertEqual(forwarded.json(), {
                                'host': f'{expected}.invalid', 'model': 'shared', 'key': f'Bearer {expected}-key',
                            })

    async def test_partial_refresh_does_not_advertise_a_lower_priority_winner(self):
        changed = config()
        changed['upstreams']['new'] = {'base_url': 'https://new.invalid/v1', 'api_key': 'new-key'}
        changed['default_upstream'] = 'new'
        self.write(changed)
        self.model_ids_by_host = {'old.invalid': ['shared'], 'new.invalid': ['shared']}
        self.blocked['new.invalid'] = asyncio.Event()
        async with proxy.lifespan(self.application):
            await until(lambda: any(r.url.host == 'new.invalid' for r in self.calls))
            async with self.client() as client:
                headers = {'authorization': 'Bearer old-token'}
                response = await client.get('/v1/models', headers=headers)
                self.assertEqual(response.json()['data'], [proxy.model_object('virtual', 'model-mapper')])
                self.blocked['new.invalid'].set()
                await self.application.state.runtime.cache_ready.wait()
                response = await client.get('/v1/models', headers=headers)
                listing = {item['id']: item['owned_by'] for item in response.json()['data']}
                self.assertEqual(listing['shared'], 'new')
                self.assertEqual(listing['old/shared'], 'old')

    async def test_duplicate_model_priority_changes_after_hot_reload(self):
        changed = config()
        changed['upstreams']['new'] = {'base_url': 'https://new.invalid/v1', 'api_key': 'new-key'}
        self.write(changed)
        self.model_ids_by_host = {'old.invalid': ['shared'], 'new.invalid': ['shared']}
        async with proxy.lifespan(self.application):
            old = self.application.state.runtime
            await old.cache_ready.wait()
            self.assertEqual(proxy.resolve_model('shared', old), ('old', 'shared', 'owner'))
            changed['default_upstream'] = 'new'
            self.write(changed)
            await until(lambda: self.application.state.runtime is not old)
            new = self.application.state.runtime
            await new.cache_ready.wait()
            async with self.client() as client:
                headers = {'authorization': 'Bearer old-token'}
                response = await client.get('/v1/models', headers=headers)
                listing = {item['id']: item['owned_by'] for item in response.json()['data']}
                self.assertEqual(listing['shared'], 'new')
                forwarded = await client.post('/v1/chat/completions', headers=headers, json={'model': 'shared'})
                self.assertEqual(forwarded.json()['host'], 'new.invalid')
                pinned = await client.post('/v1/chat/completions', headers=headers, json={'model': 'old/shared'})
                self.assertEqual(pinned.json()['host'], 'old.invalid')

    async def test_full_reload_updates_auth_mapping_upstreams_cache_and_timing(self):
        async with proxy.lifespan(self.application):
            old = self.application.state.runtime
            await old.cache_ready.wait()
            changed = config(token='new-token', upstream='new', ttl=0.025)
            self.write(changed)
            await until(lambda: self.application.state.runtime is not old)
            new = self.application.state.runtime
            await new.cache_ready.wait()
            self.assertTrue(old.retired.is_set())
            self.assertEqual(new.config, changed)
            self.assertEqual(set(new.upstream_models), {'new'})
            async with self.client() as client:
                denied = await client.get('/v1/models', headers={'authorization': 'Bearer old-token'})
                self.assertEqual(denied.status_code, 401)
                listing = await client.get('/v1/models', headers={'authorization': 'Bearer new-token'})
                self.assertEqual({m['id'] for m in listing.json()['data']}, {'virtual', 'new.invalid-model'})
                response = await client.post('/v1/chat/completions', headers={'authorization': 'Bearer new-token'}, json={'model': 'virtual'})
                self.assertEqual(response.json(), {'host': 'new.invalid', 'model': 'new-target', 'key': 'Bearer new-key'})
            initial = len([r for r in self.calls if r.url.host == 'new.invalid'])
            await until(lambda: len([r for r in self.calls if r.url.host == 'new.invalid']) > initial)
        self.assertFalse(self.application.state.background_tasks)

    async def test_same_named_upstream_changed_credentials_does_not_retain_cache(self):
        async with proxy.lifespan(self.application):
            old = self.application.state.runtime
            await old.cache_ready.wait()
            changed = config()
            changed['upstreams']['old'] = {'base_url': 'https://replacement.invalid/v2', 'api_key': 'replacement-key'}
            self.fail_hosts.add('replacement.invalid')
            self.write(changed)
            await until(lambda: self.application.state.runtime is not old)
            new = self.application.state.runtime
            await new.cache_ready.wait()
            self.assertEqual(new.upstream_models, {})
            self.assertEqual(proxy.unique_models(new), [proxy.model_object('virtual', 'model-mapper')])
            self.assertEqual(self.calls[-1].headers['authorization'], 'Bearer replacement-key')

    async def test_multiple_saves_during_debounce_are_not_lost(self):
        async with proxy.lifespan(self.application):
            old = self.application.state.runtime
            self.write(config(token='intermediate'))
            await asyncio.sleep(0.025)
            self.write(config(token='final-token'))
            await until(lambda: self.application.state.runtime is not old)
            self.assertEqual(self.application.state.runtime.config['auth']['api_key'], 'final-token')

    async def test_preserved_mtime_and_size_still_reload(self):
        async with proxy.lifespan(self.application):
            old = self.application.state.runtime
            stat = self.path.stat()
            self.write(config(token='new-token'))
            self.assertEqual(self.path.stat().st_size, stat.st_size)
            os.utime(self.path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            await until(lambda: self.application.state.runtime is not old)
            self.assertEqual(self.application.state.runtime.config['auth']['api_key'], 'new-token')

    async def test_invalid_and_missing_file_preserve_runtime_then_recover(self):
        async with proxy.lifespan(self.application):
            old = self.application.state.runtime
            self.path.write_text('auth: [unfinished', encoding='utf-8')
            await asyncio.sleep(0.085)
            self.assertIs(self.application.state.runtime, old)
            self.path.unlink()
            await asyncio.sleep(0.025)
            self.assertIs(self.application.state.runtime, old)
            self.write(config(token='recovered'))
            await until(lambda: self.application.state.runtime is not old)
            self.assertEqual(self.application.state.runtime.config['auth']['api_key'], 'recovered')

    async def test_cache_disable_enable_resets_cache_and_ready(self):
        async with proxy.lifespan(self.application):
            old = self.application.state.runtime
            await old.cache_ready.wait()
            self.write(config(cache=False))
            await until(lambda: self.application.state.runtime is not old)
            disabled = self.application.state.runtime
            self.assertTrue(disabled.cache_ready.is_set())
            self.assertEqual(disabled.upstream_models, {})
            self.write(config(cache=True, upstream='new'))
            await until(lambda: self.application.state.runtime is not disabled)
            new = self.application.state.runtime
            await new.cache_ready.wait()
            self.assertEqual(set(new.upstream_models), {'new'})

    async def test_old_refresh_and_waiting_request_keep_their_own_generation(self):
        self.blocked['old.invalid'] = asyncio.Event()
        async with proxy.lifespan(self.application):
            old = self.application.state.runtime
            async with self.client() as client:
                request = asyncio.create_task(client.post('/v1/chat/completions', headers={'authorization': 'Bearer old-token'}, json={'model': 'old.invalid-model'}))
                try:
                    await until(lambda: bool(self.calls))
                    await asyncio.sleep(0.01)
                    self.write(config(token='new-token', upstream='new'))
                    await until(lambda: self.application.state.runtime is not old)
                    new = self.application.state.runtime
                    await new.cache_ready.wait()
                    self.assertFalse(request.done())
                    self.blocked['old.invalid'].set()
                    response = await asyncio.wait_for(request, 1)
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json()['host'], 'old.invalid')
                    self.assertEqual(set(new.upstream_models), {'new'})
                finally:
                    request.cancel()
                    await asyncio.gather(request, return_exceptions=True)

    async def test_new_requests_wait_for_new_cache_not_previous_ready_flag(self):
        async with proxy.lifespan(self.application):
            old = self.application.state.runtime
            await old.cache_ready.wait()
            self.blocked['new.invalid'] = asyncio.Event()
            changed = config(upstream='new')
            changed['upstreams']['fallback'] = {'base_url': 'https://fallback.invalid/v1', 'api_key': 'fallback-key'}
            changed['default_upstream'] = 'fallback'
            self.write(changed)
            await until(lambda: self.application.state.runtime is not old)
            self.assertFalse(self.application.state.runtime.cache_ready.is_set())
            async with self.client() as client:
                request = asyncio.create_task(client.post('/v1/responses', headers={'authorization': 'Bearer old-token'}, json={'model': 'new.invalid-model'}))
                await asyncio.sleep(0.025)
                self.assertFalse(request.done())
                self.blocked['new.invalid'].set()
                response = await asyncio.wait_for(request, 1)
                self.assertEqual(response.json()['host'], 'new.invalid')

    async def test_repeated_lifespan_reads_environment_and_yaml_again(self):
        for upstream in ('old', 'new'):
            self.write(config(upstream=upstream))
            async with proxy.lifespan(self.application):
                state = self.application.state.runtime
                self.assertFalse(state.cache_ready.is_set())
                self.assertEqual(state.upstream_models, {})
                await state.cache_ready.wait()
                self.assertEqual(set(state.upstream_models), {upstream})
            self.assertFalse(hasattr(self.application.state, 'runtime'))
            self.assertFalse(self.application.state.background_tasks)
        other = self.path.with_name('other.yaml')
        other.write_text(yaml.safe_dump(config(upstream='third')), encoding='utf-8')
        with patch.dict(os.environ, {'MODEL_MAPPER_CONFIG': str(other)}):
            async with proxy.lifespan(self.application):
                self.assertEqual(self.application.state.runtime.config['default_upstream'], 'third')

    async def test_shutdown_cancels_inflight_refresh_and_watcher(self):
        self.blocked['old.invalid'] = asyncio.Event()
        async with proxy.lifespan(self.application):
            await until(lambda: bool(self.calls))
        self.assertEqual(self.cancelled, ['old.invalid'])
        self.assertFalse(self.application.state.background_tasks)
        self.assertFalse(any(t.get_name().startswith('model-proxy-') for t in asyncio.all_tasks() if t is not asyncio.current_task()))

    async def test_watcher_disable_takes_effect(self):
        async with proxy.lifespan(self.application):
            old = self.application.state.runtime
            changed = config()
            changed['config_watch']['enabled'] = False
            self.write(changed)
            await until(lambda: self.application.state.runtime is not old)
            disabled = self.application.state.runtime
            self.write(config(token='must-not-load'))
            await asyncio.sleep(0.09)
            self.assertIs(self.application.state.runtime, disabled)

    async def test_atomic_save_is_detected(self):
        async with proxy.lifespan(self.application):
            old = self.application.state.runtime
            replacement = self.path.with_suffix('.tmp')
            replacement.write_text(yaml.safe_dump(config(token='atomic-save')), encoding='utf-8')
            replacement.replace(self.path)
            await until(lambda: self.application.state.runtime is not old)
            self.assertEqual(self.application.state.runtime.config['auth']['api_key'], 'atomic-save')

    async def test_invalid_reload_does_not_log_credentials(self):
        async with proxy.lifespan(self.application):
            old = self.application.state.runtime
            with self.assertLogs(proxy.logger, level='ERROR') as logs:
                self.path.write_text('auth: [super-secret-token', encoding='utf-8')
                await asyncio.sleep(0.09)
            self.assertIs(self.application.state.runtime, old)
            self.assertNotIn('super-secret-token', '\n'.join(logs.output))

    async def test_malformed_upstream_listing_does_not_stop_refreshes(self):
        self.write(config(ttl=0.025))
        self.bad_payload_hosts.add('old.invalid')
        async with proxy.lifespan(self.application):
            state = self.application.state.runtime
            await state.cache_ready.wait()
            self.assertEqual(state.upstream_models, {})
            self.bad_payload_hosts.clear()
            await until(lambda: bool(state.upstream_models))
            self.assertEqual(set(state.upstream_models), {'old'})

    async def test_default_config_path_is_next_to_script(self):
        with patch.dict(os.environ):
            os.environ.pop('MODEL_MAPPER_CONFIG', None)
            self.assertEqual(proxy.config_path(), SOURCE.with_name('model_proxy_config.yaml'))

    async def test_bad_types_are_rejected_before_runtime_is_replaced(self):
        mutations = [
            lambda c: c.update(models=[]),
            lambda c: c.update(auth=False),
            lambda c: c.update(default_upstream=[]),
            lambda c: c['model_cache'].update(enabled='false'),
            lambda c: c['config_watch'].update(enabled='false'),
            lambda c: c['model_cache'].update(ttl_seconds=True),
            lambda c: c['model_cache'].update(request_timeout_seconds=float('nan')),
            lambda c: c['config_watch'].update(settle_seconds=float('inf')),
            lambda c: c['upstreams']['old'].update(api_key=123),
            lambda c: c['upstreams']['old'].update(api_key='bad\nkey'),
            lambda c: c['upstreams']['old'].update(api_key='\u4e2d\u6587'),
            lambda c: c['upstreams']['old'].update(base_url=123),
            lambda c: c['upstreams']['old'].update(base_url='not-a-url'),
            lambda c: c['upstreams']['old'].update(base_url='https://['),
            lambda c: c['upstreams']['old'].update(timeout=0),
            lambda c: c['upstreams']['old'].update(timeout=10 ** 1000),
            lambda c: c['models']['virtual'].update(model=123),
            lambda c: c['models']['virtual'].update(upstream=[]),
        ]
        for mutate in mutations:
            changed = config()
            mutate(changed)
            with self.subTest(config=changed):
                with self.assertRaises(RuntimeError):
                    proxy.load_config(self.path, content=yaml.safe_dump(changed).encode())

    async def test_periodic_failure_retains_cache_within_same_generation(self):
        self.write(config(ttl=0.025))
        async with proxy.lifespan(self.application):
            state = self.application.state.runtime
            await state.cache_ready.wait()
            cached = copy.deepcopy(state.upstream_models)
            count = len(self.calls)
            self.fail_hosts.add('old.invalid')
            await until(lambda: len(self.calls) > count)
            await asyncio.sleep(0.01)
            self.assertEqual(state.upstream_models, cached)

    async def test_config_can_change_before_watch_task_first_runs(self):
        async with proxy.lifespan(self.application):
            old = self.application.state.runtime
            self.write(config(token='immediate'))
            await until(lambda: self.application.state.runtime is not old)
            self.assertEqual(self.application.state.runtime.config['auth']['api_key'], 'immediate')

    async def test_model_listing_remains_nonblocking_while_refresh_is_pending(self):
        self.blocked['old.invalid'] = asyncio.Event()
        async with proxy.lifespan(self.application):
            async with self.client() as client:
                response = await asyncio.wait_for(client.get('/v1/models', headers={'x-api-key': 'old-token'}), 0.2)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()['data'], [proxy.model_object('virtual', 'model-mapper')])


class CatalogTests(unittest.TestCase):
    def state(self, cached=None, aliases=None):
        cfg = config(upstream='first')
        cfg['upstreams']['preferred'] = {'base_url': 'https://preferred.invalid/v1', 'api_key': 'preferred-key'}
        cfg['upstreams']['last'] = {'base_url': 'https://last.invalid/v1', 'api_key': 'last-key'}
        cfg['default_upstream'] = 'preferred'
        cfg['models'] = aliases or {}
        state = proxy.RuntimeState(cfg)
        cached = cached if cached is not None else {'first': ['shared'], 'preferred': ['shared']}
        state.upstream_models = {name: [] for name in cfg['upstreams']}
        state.upstream_models.update({
            name: [proxy.model_object(model_id, name) for model_id in ids]
            for name, ids in cached.items()
        })
        return state

    def listing(self, state):
        rows = proxy.unique_models(state)
        self.assertEqual(len(rows), len({item['id'] for item in rows}))
        return {item['id']: item['owned_by'] for item in rows}

    def test_duplicate_listing_and_route_prefer_default_over_cache_order(self):
        state = self.state()
        self.assertEqual(self.listing(state)['shared'], 'preferred')
        self.assertEqual(proxy.resolve_model('shared', state), ('preferred', 'shared', 'owner'))

    def test_each_duplicate_provider_has_a_distinct_selectable_id(self):
        state = self.state()
        self.assertEqual(self.listing(state), {
            'shared': 'preferred', 'preferred/shared': 'preferred', 'first/shared': 'first',
        })
        self.assertEqual(proxy.resolve_model('first/shared', state), ('first', 'shared', 'qualified'))
        self.assertEqual(proxy.resolve_model('preferred/shared', state), ('preferred', 'shared', 'qualified'))

    def test_default_not_advertising_uses_yaml_order_not_cache_order(self):
        state = self.state({'last': ['shared'], 'first': ['shared']})
        self.assertEqual(self.listing(state)['shared'], 'first')
        self.assertEqual(proxy.resolve_model('shared', state), ('first', 'shared', 'owner'))

    def test_explicit_mapping_overrides_the_duplicate_short_name(self):
        state = self.state(aliases={'shared': {'upstream': 'last', 'model': 'remapped'}})
        self.assertEqual(self.listing(state)['shared'], 'model-mapper')
        self.assertEqual(proxy.resolve_model('shared', state), ('last', 'remapped', 'mapping'))
        self.assertEqual(proxy.resolve_model('first/shared', state), ('first', 'shared', 'qualified'))

    def test_explicit_mapping_overrides_a_generated_selector(self):
        state = self.state(aliases={'preferred/shared': {'upstream': 'last', 'model': 'remapped'}})
        self.assertEqual(self.listing(state)['preferred/shared'], 'model-mapper')
        self.assertEqual(proxy.resolve_model('preferred/shared', state), ('last', 'remapped', 'mapping'))

    def test_native_id_is_not_shadowed_by_a_generated_selector(self):
        state = self.state({'first': ['shared'], 'preferred': ['shared'], 'last': ['preferred/shared']})
        self.assertNotIn('preferred/shared', self.listing(state))
        with self.assertRaises(proxy.HTTPException) as error:
            proxy.resolve_model('preferred/shared', state)
        self.assertEqual(error.exception.status_code, 409)
        self.assertEqual(proxy.resolve_model('last/preferred/shared', state), ('last', 'preferred/shared', 'qualified'))

    def test_selector_native_collision_is_rejected_after_process_restart(self):
        state = self.state({'first': ['shared'], 'preferred': ['shared'], 'last': ['first/shared']})
        with self.assertRaises(proxy.HTTPException) as error:
            proxy.resolve_model('first/shared', state)
        self.assertEqual(error.exception.status_code, 409)
        self.assertEqual(proxy.resolve_model('last/first/shared', state), ('last', 'first/shared', 'qualified'))

    def test_native_ids_containing_slashes_are_forwarded_intact(self):
        state = self.state({'first': ['organization/shared'], 'preferred': ['organization/shared']})
        self.assertEqual(self.listing(state)['organization/shared'], 'preferred')
        self.assertEqual(proxy.resolve_model('first/organization/shared', state), ('first', 'organization/shared', 'qualified'))
        self.assertEqual(proxy.resolve_model('organization/shared', state), ('preferred', 'organization/shared', 'owner'))

    def test_repeated_rows_from_one_provider_do_not_create_false_duplicates(self):
        state = self.state({'first': ['shared', 'shared']})
        self.assertEqual(self.listing(state), {'shared': 'first'})

    def test_unconfigured_cached_upstreams_are_not_advertised(self):
        state = self.state({'first': ['shared'], 'removed': ['shared', 'retired-model']})
        self.assertEqual(self.listing(state), {'shared': 'first'})

    def test_nonduplicated_ids_keep_the_existing_listing(self):
        state = self.state({'first': ['first-only'], 'preferred': ['preferred-only']})
        self.assertEqual(self.listing(state), {'preferred-only': 'preferred', 'first-only': 'first'})

    def test_unknown_model_is_rejected_when_discovery_is_enabled(self):
        state = self.state()
        with self.assertRaises(proxy.HTTPException) as error:
            proxy.resolve_model('unadvertised', state)
        self.assertEqual(error.exception.status_code, 404)

    def test_disabled_discovery_explicitly_allows_default_passthrough(self):
        state = self.state({})
        state.config['model_cache']['enabled'] = False
        self.assertEqual(proxy.resolve_model('unadvertised', state), ('preferred', 'unadvertised', 'default'))
        self.assertEqual(proxy.resolve_model('first/unadvertised', state), ('first', 'unadvertised', 'qualified'))

    def test_every_discovered_listing_owner_matches_its_resolved_route(self):
        state = self.state({'last': ['shared', 'last-only'], 'first': ['shared', 'first-only'], 'preferred': ['shared']})
        for model_id, owner in self.listing(state).items():
            with self.subTest(model=model_id):
                self.assertEqual(proxy.resolve_model(model_id, state)[0], owner)


if __name__ == '__main__':
    unittest.main(verbosity=2)

from __future__ import annotations

import dataclasses
import json
import os
import socket
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import Response, StreamingResponse

from app.main import create_app
from scripts import memory_relay as worker
from tests.conftest import make_key


@contextmanager
def loopback(app):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        sock.listen()
        server = uvicorn.Server(uvicorn.Config(app, log_level='error', lifespan='off', ws='none'))
        thread = threading.Thread(target=server.run, kwargs={'sockets': [sock]}, daemon=True)
        thread.start()
        try:
            yield f'http://127.0.0.1:{sock.getsockname()[1]}'
        finally:
            server.should_exit = True
            thread.join(timeout=5)
            assert not thread.is_alive()


def invoke(env, name, **arguments):
    script = Path(__file__).resolve().parents[1] / 'mcp/k11s-mcp/server.py'
    messages = [
        {'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {'protocolVersion': '2025-03-26'}},
        {'jsonrpc': '2.0', 'method': 'notifications/initialized'},
        {'jsonrpc': '2.0', 'id': 2, 'method': 'tools/call', 'params': {'name': name, 'arguments': arguments}},
    ]
    proc = subprocess.run(
        [sys.executable, '-B', str(script)], input=''.join(json.dumps(m) + '\n' for m in messages),
        text=True, env=env, capture_output=True, timeout=10, check=True,
    )
    init, response = [json.loads(line) for line in proc.stdout.splitlines()]
    assert init['result']['serverInfo']['name'] == 'k11s'
    assert response['id'] == 2
    result = response['result']
    assert not result.get('isError'), result['content'][0]['text'][:160]
    return json.loads(result['content'][0]['text'])


def test_stdio_workspace_round_trip(settings, tmp_path):
    root = tmp_path / 'workspaces'
    root.mkdir(mode=0o750)
    root.chmod(0o2750)
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'demo.py').write_text('v = 1\n')
    large = os.urandom(3 * 1024 * 1024 + 13)
    (source / 'fixture.bin').write_bytes(large)
    (source / 'not-selected').touch()
    app = create_app(dataclasses.replace(settings, agy_workspace_root=root))
    db = app.state.db
    db.init_schema()
    try:
        _, key = make_key(db, scopes=['agy'])
        with loopback(app) as url:
            key_file = tmp_path / 'workspace-key'
            key_file.write_text(key)
            env = {'HOME': str(tmp_path), 'PATH': os.defpath, 'K11S_BASE_URL': url,
                   'K11S_WORKSPACE_KEY_FILE': str(key_file), 'K11S_SPLIT_DISPATCH': '1'}
            wid = invoke(env, 'workspace_create')['workspace_id']
            synced = invoke(env, 'workspace_sync', workspace_id=wid, root=str(source), files=['demo.py', 'fixture.bin'])
            remote = Path(synced['cwd'])
            assert remote.is_relative_to(root) and (remote / 'demo.py').read_text() == 'v = 1\n'
            assert not (remote / 'not-selected').exists()
            (remote / 'demo.py').write_text('v = 2\n')
            (remote / 'report.txt').write_text('verified\n')
            env.update(K11S_SURFACE='dispatcher', K11S_DISPATCH_WORKSPACES='1')
            review = invoke(env, 'workspace_diff', workspace_id=wid)
            assert 'demo.py' in json.dumps(review) and 'report.txt' in json.dumps(review)
            out = tmp_path / 'review'
            invoke(env, 'workspace_download', workspace_id=wid, digest=review['digest'], destination=str(out))
            assert (out / 'demo.py').read_text() == 'v = 2\n'
            assert (out / 'fixture.bin').read_bytes() == large
            assert (out / 'report.txt').read_text() == 'verified\n'
            assert (source / 'demo.py').read_text() == 'v = 1\n'
            invoke(env, 'workspace_cleanup', workspace_id=wid, digest=review['digest'], confirm=True)
            assert not remote.exists()
    finally:
        db.close()


def test_role_boundaries(tmp_path):
    script = Path(__file__).resolve().parents[1] / 'mcp/k11s-mcp/server.py'
    for settings, count, forbidden in [
        ({'K11S_SPLIT_DISPATCH': '1'}, 31, 'agy_remote_status'),
        ({'K11S_SURFACE': 'dispatcher'}, 9, 'workspace_create'),
        ({'K11S_SURFACE': 'dispatcher', 'K11S_DISPATCH_WORKSPACES': '1'}, 14, 'api'),
        ({'K11S_SURFACE': 'remote', 'K11S_DISPATCH_WORKSPACES': '1'}, 3, 'memory_store'),
    ]:
        env = {'HOME': str(tmp_path), 'PATH': os.defpath, 'K11S_BASE_URL': 'http://127.0.0.1:1', **settings}
        req = [{'id': 1, 'method': 'tools/list'}, {'id': 2, 'method': 'tools/call', 'params': {'name': forbidden}}]
        proc = subprocess.run([sys.executable, '-IB', str(script)], input=''.join(json.dumps(m)+'\n' for m in req),
                              text=True, env=env, capture_output=True, timeout=5, check=True)
        catalog, refusal = [json.loads(line)['result'] for line in proc.stdout.splitlines()]
        names = {tool['name'] for tool in catalog['tools']}
        assert len(names) == count and forbidden not in names
        assert refusal['isError'] and '未开放' in refusal['content'][0]['text']
        if count == 14:
            assert all(name.startswith(('workspace_', 'agy_remote_')) for name in names)


def test_remote_stdio_to_local_memory(settings, tmp_path, monkeypatch):
    project = str(tmp_path / 'project')
    tag = worker.derive_project_tag(project)
    bridge = FastAPI()
    observed = []

    @bridge.post('/mcp')
    async def handle(request: Request):
        message = await request.json()
        observed.append((request.headers.get('authorization') is None, message['params']))
        items = [
            {'type': 'memory', 'content': 'selected', 'projectPath': project, 'sessionId': 'not-shared'},
            {'type': 'memory', 'content': 'other', 'projectPath': project + '/other'},
            {'type': 'prompt', 'content': 'private', 'projectPath': project},
        ]
        result = {'content': [{'type': 'text', 'text': json.dumps({'items': items})}]}
        return {'jsonrpc': '2.0', 'id': message['id'], 'result': result}

    app = create_app(dataclasses.replace(settings, memory_relay_tag=tag))
    ready = threading.Event()
    claim = app.state.memory_relay.next

    async def next_job(wait=None):
        ready.set()
        return await claim(wait)

    monkeypatch.setattr(app.state.memory_relay, 'next', next_job)
    db = app.state.db
    db.init_schema()
    try:
        _, relay_key = make_key(db, scopes=['memory_relay'])
        _, reader_key = make_key(db, scopes=['memory'])
        key_file = tmp_path / 'test-reader'
        key_file.touch(mode=0o600)
        key_file.write_text(reader_key)
        with loopback(bridge) as source, loopback(app) as url, ThreadPoolExecutor(max_workers=1) as pool:
            monkeypatch.setattr(worker, 'BRIDGE_URL', source + '/mcp')
            cfg = worker.RelayConfig(url, relay_key, tag, project, poll_wait=4)
            result = pool.submit(worker.run_once, cfg)
            assert ready.wait(3)
            env = {
                'HOME': str(tmp_path), 'PATH': os.defpath, 'K11S_BASE_URL': url,
                'K11S_SURFACE': 'remote', 'K11S_API_KEY_FILE': str(key_file),
                'K11S_MEMORY_PROJECT_ALIASES': json.dumps({'xiaobo2010': tag}),
            }
            page = invoke(env, 'memory_list', pageSize=3)
            assert result.result(timeout=5)
            assert page['items'] == [{'type': 'memory', 'content': 'selected'}]
            assert observed == [(True, {'name': 'memory_list', 'arguments': {
                'tag': tag, 'page': 1, 'pageSize': 3, 'includePrompts': False,
            }})]
    finally:
        db.close()


def test_dispatcher_stdio_session_with_simulated_upstream(settings, tmp_path):
    upstream = FastAPI()
    observed = []

    @upstream.post('/mcp')
    async def simulate(request: Request):
        message = await request.json()
        method = message['method']
        observed.append((method, request.headers.get('mcp-session-id'), 'authorization' in request.headers))
        if method == 'notifications/initialized':
            return Response(status_code=202)
        if method == 'initialize':
            result = {'protocolVersion': '2025-03-26', 'capabilities': {'tools': {}}}
        else:
            assert message['params']['name'] == 'agy_status'
            result = {'content': [{'type': 'text', 'text': json.dumps({'state': 'simulated'})}]}

        async def events():
            yield b': ready\n\n'
            yield b'data: {"jsonrpc":"2.0","method":"notifications/progress"}\n\n'
            reply = json.dumps({'jsonrpc': '2.0', 'id': message['id'], 'result': result})
            yield 'data: ' + reply[:12]
            yield reply[12:] + '\n\n'

        return StreamingResponse(events(), media_type='text/event-stream', headers={'Mcp-Session-Id': 'simulated'})

    with loopback(upstream) as source:
        app = create_app(dataclasses.replace(settings, agy_mcp_url=source + '/mcp', agy_mcp_token=''))
        db = app.state.db
        db.init_schema()
        try:
            _, key = make_key(db, scopes=['agy'])
            key_file = tmp_path / 'test-dispatcher'
            key_file.touch(mode=0o600)
            key_file.write_text(key)
            with loopback(app) as url:
                env = {
                    'HOME': str(tmp_path), 'PATH': os.defpath, 'K11S_BASE_URL': url,
                    'K11S_SURFACE': 'dispatcher', 'K11S_API_KEY_FILE': str(key_file),
                }
                assert invoke(env, 'agy_remote_status', job_id='simulated') == {'state': 'simulated'}
                assert observed == [
                    ('initialize', None, False), ('notifications/initialized', 'simulated', False),
                    ('tools/call', 'simulated', False),
                ]
        finally:
            db.close()

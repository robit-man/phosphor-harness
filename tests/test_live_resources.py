from threading import Event
from types import SimpleNamespace
from pathlib import Path

import httpx
import pytest

from sophon_harness.resources import available_catalog, filter_discovery, resource_context
from sophon_harness.tools import PortalTools


def schema(name, **properties):
    return {'type': 'function', 'function': {'name': name, 'description': name,
            'parameters': {'type': 'object', 'properties': properties}}}


def enum(*values):
    return {'type': 'string', 'enum': list(values)}


CAMERA = schema('request_camera_view', mode=enum('still', 'motion'))
SEARCH = schema('tool_search', family=enum('camera', 'peripherals', 'shell', 'uncertain'))
NETWORK = schema('network_io', action=enum('status', 'wifi_scan', 'tcp_exchange'))
SHELL = schema('shell')
FAMILIES = {'camera': ['request_camera_view'], 'peripherals': ['network_io', 'bluetooth_io', 'serial_io'],
            'shell': ['shell']}


def test_inventory_filters_entire_model_catalog_without_mutating_configured_schema():
    configured = [CAMERA, SEARCH, NETWORK, SHELL, schema('bluetooth_io'), schema('serial_io'), schema('camera_qr')]
    filtered = available_catalog(configured, {'network_interfaces': 2}, FAMILIES, visual_session=True)
    assert [row['function']['name'] for row in filtered] == ['tool_search', 'network_io', 'shell']
    assert filtered[0]['function']['parameters']['properties']['family']['enum'] == ['peripherals', 'shell', 'uncertain']
    assert filtered[1]['function']['parameters']['properties']['action']['enum'] == ['status', 'tcp_exchange']
    assert 'wifi_scan' in NETWORK['function']['parameters']['properties']['action']['enum']
    assert 'camera' not in resource_context({'network_interfaces': 2}, visual_session=True)
    hotplug = available_catalog(configured, {'camera': 1, 'wifi': 1, 'bluetooth': 1}, FAMILIES, visual_session=True)
    assert [row['function']['name'] for row in hotplug] == ['request_camera_view', 'tool_search', 'network_io', 'shell', 'bluetooth_io', 'camera_qr']
    assert hotplug[0]['function']['parameters']['properties']['mode']['enum'] == ['still']
    assert not any(row['function']['name'].startswith('camera') or row['function']['name'] == 'request_camera_view'
                   for row in available_catalog(configured, {'camera': 1}, FAMILIES, visual_session=False))


def test_discovery_filters_all_model_visible_metadata():
    names = {'shell', 'network_io'}
    receipt = {'allowlisted_only': True, 'family': 'uncertain', 'available_tools': ['shell', 'request_camera_view'],
               'suggested_tools': ['request_camera_view'], 'safe_tools': ['shell', 'request_camera_view'],
               'results': [{'name': 'request_camera_view'}, {'name': 'shell'}],
               'available_families': [{'name': 'camera', 'description': 'physical camera'}, {'name': 'shell'}],
               'tool_families': [{'name': 'peripherals', 'tools': ['network_io', 'serial_io', 'bluetooth_io']}]}
    result = filter_discovery(receipt, names, FAMILIES)
    assert result['available_tools'] == result['safe_tools'] == ['shell']
    assert result['suggested_tools'] == []
    assert result['results'] == [{'name': 'shell'}]
    assert result['available_families'] == [{'name': 'shell', 'tools': ['shell']}]
    assert result['tool_families'] == [{'name': 'peripherals', 'tools': ['network_io']}]
    assert 'camera' not in str(result)


@pytest.mark.parametrize("stable", [False, True])
def test_real_turn_refreshes_resources_on_same_portal_connection(tmp_path, stable):
    token = tmp_path / 'token'
    token.write_text('z' * 32)
    token.chmod(0o600)
    resources = {'audio_input': 1, 'hardware_monitors': 2}
    seen = []
    warm_context = None

    def handler(request):
        if request.url.path == '/api/tools':
            return httpx.Response(200, json={'tools': [CAMERA, SEARCH, SHELL]})
        if request.url.path == '/api/harness/resources':
            return httpx.Response(200, json={'resources': resources, 'families': FAMILIES, 'working_directory': str(tmp_path), 'observations': {'default_audio_input': 'actual_mic', 'hardware_monitor_drivers': ['chip']}})
        return httpx.Response(200, json={'result': {'allowlisted_only': True, 'family': 'uncertain',
            'available_tools': ['request_camera_view', 'shell'], 'suggested_tools': ['request_camera_view', 'shell'],
            'results': [{'name': 'request_camera_view'}, {'name': 'shell'}]}})

    def turn(messages, *, dispatch, tools, **options):
        from training_suite.models.native_turn import NativeToolCall
        names = [tool['function']['name'] for tool in tools]
        result = dispatch(NativeToolCall('discovery', 'tool_search', {'family': 'uncertain'}), Event())
        if stable:
            assert messages[0]['content'] == 'Talk naturally.\n\n' + warm_context
            assert messages[-1]['content'].startswith('Hello\n\nCurrent local runtime observations')
            assert 'actual_mic' not in messages[-1]['content']
            assert 'activity_state' in messages[-1]['content']
        seen.append((messages[0]['content'], names, result.data))
        yield result

    runtime = SimpleNamespace(backplane=SimpleNamespace(observe_camera=lambda *_: '', stable_native_prefix=stable),
                              run_committed_turn=turn)
    with PortalTools('http://127.0.0.1', token, transport=httpx.MockTransport(handler)) as portal:
        for _ in range(3):
            if stable:
                _, warm_context = portal.native_prefix_context(visual_session=True)
            options = {'media': SimpleNamespace()} if stable else {}
            list(portal.run_committed_turn(runtime, [{'role': 'system', 'content': 'Talk naturally.'},
                                                    {'role': 'user', 'content': 'Hello'}], **options))
            if 'camera' in resources:
                del resources['camera']
            else:
                resources['camera'] = 1
    assert 'camera' not in str(seen[0])
    assert 'request_camera_view' in seen[1][1]
    assert 'camera' not in str(seen[2])
    assert 'hardware_monitors' in seen[0][0]
    assert str(tmp_path) in seen[0][0]
    assert 'base for relative workspace paths' in seen[0][0]
    assert 'actual_mic' in seen[0][0]
    assert 'chip' in seen[0][0]


def test_placeholder_uart_is_not_a_connected_serial_resource(tmp_path):
    from sophon_harness.resources import _configured_serial

    port = tmp_path / 'ttyS4'
    port.mkdir()
    (port / 'type').write_text('0\n')
    assert not _configured_serial(port)
    (port / 'type').write_text('4\n')
    assert _configured_serial(port)
    (port / 'type').unlink()
    assert _configured_serial(port)

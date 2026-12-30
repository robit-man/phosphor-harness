"""Passive, per-turn inventory of host resources and usable tool interfaces."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import shutil
import subprocess

from .computer import display_available


def _entries(path, pattern='*'):
    return [entry for entry in path.glob(pattern) if entry.exists()]


def _command(*args):
    if not shutil.which(args[0]):
        return None
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL, timeout=0.6)
    except (OSError, subprocess.SubprocessError):
        return None


def camera_nodes(configured=(), *, dev=Path('/dev')):
    """Inspect device metadata without opening a video node or starting capture."""
    if not shutil.which('ffmpeg'):
        return []
    nodes = map(Path, configured) if configured else _entries(dev, 'video*')
    available = []
    for node in nodes:
        if not node.is_char_device() or not os.access(node, os.R_OK):
            continue
        properties = _command('udevadm', 'info', '--query=property', '--name', str(node)) or ''
        capabilities = next((line.partition('=')[2] for line in properties.splitlines()
                             if line.startswith('ID_V4L_CAPABILITIES=')), '')
        if capabilities and ':capture:' not in capabilities:
            continue
        available.append(str(node))
    return available


def _configured_serial(entry):
    # 8250 drivers allocate placeholder ttyS nodes even without a UART.
    # A reported type of zero is the kernel's PORT_UNKNOWN, not a usable port.
    try:
        return int((entry / 'type').read_text().strip()) != 0
    except (OSError, ValueError):
        return True


def host_resources(*, camera_count=0, sys=Path('/sys'), dev=Path('/dev'), proc=Path('/proc'), observations=None):
    classes = sys / 'class'
    network = _entries(classes / 'net')
    wireless = [entry for entry in network if (entry / 'wireless').exists() or (entry / 'phy80211').exists()]
    controllers = [entry for entry in _entries(classes / 'bluetooth', 'hci*') if entry.name[3:].isdigit()]
    consoles = set()
    try:
        consoles = {line.split()[0] for line in (proc / 'consoles').read_text().splitlines() if line.split()}
        consoles.update((classes / 'tty/console/active').read_text().split())
    except OSError:
        pass
    serial = [entry for entry in _entries(classes / 'tty')
              if entry.name not in consoles and (entry / 'device').exists() and _configured_serial(entry)
              and (dev / entry.name).is_char_device() and os.access(dev / entry.name, os.R_OK | os.W_OK)]
    screen_brightness = _entries(classes / 'backlight')
    if not screen_brightness and display_available():
        response = _command('busctl', '--user', '--timeout=500ms', '--json=short', 'get-property',
                            'org.gnome.SettingsDaemon.Power', '/org/gnome/SettingsDaemon/Power',
                            'org.gnome.SettingsDaemon.Power.Screen', 'Brightness')
        try:
            if response and 0 <= json.loads(response)['data'] <= 100:
                screen_brightness = ['desktop-api']
        except (ValueError, TypeError, KeyError):
            pass
    keyboard_lights = _entries(classes / 'leds', '*kbd_backlight*')
    if not keyboard_lights and display_available():
        response = _command('busctl', '--system', '--timeout=500ms', '--json=short', 'call',
                            'org.freedesktop.UPower', '/org/freedesktop/UPower/KbdBacklight',
                            'org.freedesktop.UPower.KbdBacklight', 'GetMaxBrightness')
        try:
            if response and json.loads(response)['data'][0] > 0:
                keyboard_lights = ['desktop-api']
        except (ValueError, TypeError, KeyError, IndexError):
            pass
    sinks = _command('pactl', 'get-default-sink')
    sources = _command('pactl', 'get-default-source')
    hardware_monitors = _entries(classes / 'hwmon')
    resources = {
        'desktop': int(display_available()), 'camera': camera_count,
        'audio_output': int(bool(sinks and sinks.strip())),
        'audio_input': int(bool(sources and sources.strip() and not sources.strip().endswith('.monitor'))),
        'wifi': len(wireless), 'bluetooth': len(controllers), 'serial': len(serial),
        'screen_backlight': len(screen_brightness),
        'keyboard_backlight': len(keyboard_lights),
        'usb': sum((entry / 'idVendor').exists() for entry in _entries(sys / 'bus/usb/devices')),
        'hardware_monitors': len(hardware_monitors),
        'thermal_zones': len(_entries(classes / 'thermal', 'thermal_zone*')),
        'iio_sensors': len(_entries(sys / 'bus/iio/devices', 'iio:device*')),
        'power_supplies': len(_entries(classes / 'power_supply')),
        'input_devices': len(_entries(classes / 'input', 'event*')),
        'network_interfaces': sum((entry / 'device').exists() for entry in network),
    }
    if observations is not None:
        # Use only observed identifiers, never attach peripheral-provided prose
        # or serial numbers to the conversational system context.
        sensor_drivers = set()
        for monitor in hardware_monitors:
            try:
                name = (monitor / 'name').read_text().strip()
            except OSError:
                continue
            if name and len(name) <= 64 and all(c.isalnum() or c in '._-' for c in name):
                sensor_drivers.add(name)
        values = {
            'default_audio_output': sinks.strip() if resources['audio_output'] else None,
            'default_audio_input': sources.strip() if resources['audio_input'] else None,
            'wifi_interfaces': sorted(entry.name for entry in wireless),
            'bluetooth_controllers': sorted(entry.name for entry in controllers),
            'serial_ports': sorted(str(dev / entry.name) for entry in serial),
            'hardware_monitor_drivers': sorted(sensor_drivers),
        }
        observations.update({key: value for key, value in values.items() if value})
    return {name: count for name, count in resources.items() if count > 0}


_REQUIRED_RESOURCE = {
    'request_camera_view': 'camera', 'camera_qr': 'camera',
    'get_memory_activity': 'memory_status', 'get_runtime_activity': 'runtime_status',
    'computer': 'desktop', 'native_ui': 'desktop', 'gui_interact': 'desktop',
    'scan_wifi_networks': 'wifi', 'scan_bluetooth_devices': 'bluetooth',
    'bluetooth_io': 'bluetooth', 'serial_io': 'serial',
}


def available_catalog(definitions, resources, families, *, visual_session):
    """Keep the configured catalog intact; project usable schemas for this turn."""
    result = []
    known_families = bool(families)
    families = {**families, 'desktop': [*families.get('desktop', ()), 'computer', 'desktop_controls'],
                'peripherals': [*families.get('peripherals', ()), 'scan_wifi_networks', 'scan_bluetooth_devices']}
    for definition in definitions:
        name = definition['function']['name']
        requirement = _REQUIRED_RESOURCE.get(name)
        if requirement and not resources.get(requirement):
            continue
        if name in {'request_camera_view', 'camera_qr'} and not visual_session:
            continue
        if name == 'desktop_controls' and not (resources.get('desktop') or resources.get('audio_output')):
            continue
        item = copy.deepcopy(definition)
        function = item['function']
        props = function['parameters'].get('properties', {})
        if name == 'network_io' and not resources.get('wifi') and 'action' in props:
            props['action']['enum'] = [action for action in props['action']['enum'] if not action.startswith('wifi_')]
            function['description'] = 'Observe network interfaces, discover local services and exchange TCP or UDP data with explicit endpoints.'
        if name == 'peripheral_inventory':
            function['description'] = 'Passively inspect attached hardware, host device classes, interfaces, permissions and detailed inventory by scope.'
        if name == 'capture_view' and 'surface' in props:
            if not resources.get('desktop'):
                props['surface']['enum'] = ['browser']
            function['description'] = ('Capture an image of the selected surface. Browser is the managed Chromium tab. '
                                       'For the operator’s desktop and installed apps use desktop or computer.')
        if name == 'browser_interact':
            function['description'] = ('Operate a separate managed Chromium tab with an isolated profile. '
                                       'For a named browser, existing desktop window, or signed-in profile use desktop tools. '
                                       + function.get('description', ''))
        if name == 'follow_verified_browser_link':
            function['description'] = ('Follow a link in the managed Chromium tab. '
                                       + function.get('description', ''))
        if name == 'request_camera_view' and 'mode' in props:
            props['mode']['enum'] = ['still']
            function['description'] = ('Get a still image of the physical surroundings through the attached camera when requested. '
                                       'For the desktop, windows or browser tabs use the appropriate screen tool.')
        if name == 'desktop_controls' and 'action' in props:
            actions = props['action']['enum']
            if not resources.get('screen_backlight'):
                actions = [action for action in actions if not action.startswith('brightness_')]
            if not resources.get('keyboard_backlight'):
                actions = [action for action in actions if not action.startswith('keyboard_brightness_')]
            if not resources.get('audio_output'):
                actions = [action for action in actions if not action.startswith(('volume_', 'mute', 'unmute', 'audio_', 'media_'))]
            if not resources.get('desktop'):
                actions = [action for action in actions if not action.startswith(('window_', 'application_'))]
            props['action']['enum'] = actions
            if not resources.get('keyboard_backlight'):
                props.pop('device', None)
            if 'level' in props:
                props['level']['description'] = 'Requested percentage for a listed level-setting action.'
            function['description'] = (
                'Discover, open and focus installed desktop applications, including the requested browser. '
                'Use application_status for its ID, application_open with a known URL, and window_status to verify. '
                'Also operate available media, display, keyboard and speaker controls.'
                if resources.get('desktop') else 'Operate available media and speaker controls and inspect their results.'
            )
        result.append(item)
    names = {tool['function']['name'] for tool in result}
    for item in result:
        function = item['function']
        if function['name'] == 'tool_search':
            family = function['parameters'].get('properties', {}).get('family', {})
            if 'enum' in family:
                family['enum'] = [name for name in family['enum'] if name == 'uncertain' or
                                  (name in families and names.intersection(families[name])) or
                                  (not known_families and (name not in {'camera', 'qr'} or resources.get('camera')))]
    return result


def resource_context(resources, *, visual_session, working_directory=None, observations=None):
    reported = {name: count for name, count in resources.items() if count > 0 and
                (name != 'camera' or visual_session)}
    context = []
    if working_directory:
        context.append('Bash starts in this working directory, which is also the base for relative workspace paths: '
                       + json.dumps(working_directory, ensure_ascii=False) + '. Inspect the requested location first; '
                         'expand the search scope only when required by the actual request.')
    if reported:
        context.append('Current host inventory, observed by the runtime (counts by resource type): '
                       + json.dumps(reported, sort_keys=True, separators=(',', ':'))
                       + '. Use the exposed tool interfaces or shell to inspect details when needed. '
                         'Device presence does not establish a successful operation.')
    if observations:
        context.append('Currently observed local device identifiers and runtime state (evidence): ' +
                       json.dumps(observations, sort_keys=True, separators=(',', ':'), ensure_ascii=False) + '.')
    return '\n'.join(context)


def filter_discovery(receipt, names, families):
    """Apply the same live catalog to all discovery and capability receipts."""
    result = dict(receipt)
    for key in ('available_tools', 'suggested_tools', 'safe_tools'):
        if isinstance(result.get(key), list):
            result[key] = [name for name in result[key] if name in names]
    if result.get('allowlisted_only') is True and isinstance(result.get('results'), list):
        result['results'] = [row for row in result['results'] if isinstance(row, dict) and row.get('name') in names]
    for key in ('tool_families', 'available_families'):
        if isinstance(result.get(key), list):
            filtered = []
            for row in result[key]:
                if not isinstance(row, dict):
                    continue
                members = [name for name in row.get('tools', families.get(row.get('name'), ())) if name in names]
                if members:
                    filtered.append({'name': row['name'], 'tools': members})
            result[key] = filtered
    if result.get('allowlisted_only') is True and result.get('family') != 'uncertain':
        found = result.get('available_tools', [])
        result['next_action'] = ('Use a discovered interface if needed. If the request is already resolved, answer.' if found
                                 else 'No matching interface is currently exposed. Use the observed capabilities or shell if relevant.')
    return result

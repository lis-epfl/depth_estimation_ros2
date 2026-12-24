import os
import socket
import sys
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.logging import get_logger
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

PARAMS = 'depth_omninxt_params.yaml'


def package_root():
    """The package's source folder when the workspace was built with --symlink-install (files added after the build, such as the
    TensorRT engine and the drone's calibration, are then found without rebuilding); otherwise the installed share folder."""
    share = get_package_share_directory('depth_estimation_ros2')
    return os.path.dirname(os.path.dirname(os.path.realpath(os.path.join(share, 'config', PARAMS))))


def body_mask_folder(root, choice, names, f9):
    """Folder with the pictures cam0.png .. cam3.png that hide the drone's own parts; '' = no masks (docs/calibration_and_masks.md).
    own: the mask made on this drone, config/calibration/body_masks/<name> (git does not track it: an update keeps it), else the one that
    the package has for it, config/body_masks/<name>, else none: on this airframe the propeller guard lies below the view that is measured.
    The common mask 'fleet' hides 4 to 9 % of the view as well, and a map that clears directions without points takes that for free space.
    auto: own with the networks f10 and f9; fleet with f8 and f7, as in the version of 2026-12-21."""
    if choice == 'auto':
        choice = 'own' if f9 else 'fleet'
    if choice == 'none':
        return ''
    bases = [os.path.join(root, 'config', 'calibration', 'body_masks'), os.path.join(root, 'config', 'body_masks')]
    names = [n.strip('/').split('/')[0] for n in names if n.strip('/')] if choice == 'own' else [choice]
    folder = next((d for d in (os.path.join(b, n) for b in bases for n in names) if os.path.isdir(d)), '')      # (a path stays a path)
    if not folder and choice == 'own':
        return ''
    if not all(os.path.exists(os.path.join(folder, f'cam{k}.png')) for k in range(4)):      # an error must not change the mask without a word
        raise RuntimeError(f'body_mask: {folder or choice} does not hold cam0.png .. cam3.png (auto | own | none | a folder of {" or ".join(bases)} | a path)')
    return folder


def entry(path, name):
    """What a settings file says about a parameter under the node's own name, else None. ROS lets such an entry win over the launch argument"""
    try:
        with open(path, encoding='utf-8') as f:
            tree = yaml.safe_load(f)
        for key, below in tree.items():
            if str(key).strip('/') in ('depth_estimation_node', '**/depth_estimation_node') and name in below['ros__parameters']:
                return below['ros__parameters'][name]
    except (OSError, ValueError, yaml.YAMLError, AttributeError, KeyError, TypeError):      # (no such file, or a damaged one: ROS says what is wrong with it)
        pass
    return None


def name_unknown_arguments(context):
    """ROS leaves out an argument that a launch file does not have, without a word: with calibration:=... instead of calibration_file:=... the drone would fly another
    calibration than the one named. (Only when this file is the one that was started: otherwise the command line belongs to the file that includes it.)"""
    if not any(os.path.basename(a) == os.path.basename(__file__) for a in sys.argv):
        return
    known = {a.name for a in generate_launch_description().get_launch_arguments()}
    for name in [a.split(':=')[0] for a in context.argv if ':=' in a]:
        if name not in known:
            get_logger('launch').warning(f'UNKNOWN ARGUMENT {name}: this launch file has none of this name, it has NO EFFECT (arguments: {", ".join(sorted(known))}; '
                                         'every other parameter of the node goes into the drone_params_file)')


def tell_settings(path):
    """Name the settings file of this drone. ROS reads only the part of such a file that stands under the node's name: under another first line, for example the name of the
    package, nothing in it has an effect, and nobody says so"""
    def names(tree):
        for key, below in tree.items() if isinstance(tree, dict) else ():
            yield str(key).strip('/').split('/')[-1]
            if key != 'ros__parameters':
                yield from names(below)
    try:
        with open(path, encoding='utf-8') as f:
            found = list(names(yaml.safe_load(f)))
    except (OSError, ValueError, yaml.YAMLError):                # (a damaged file: ROS says what is wrong with it)
        return
    if any(n in ('depth_estimation_node', '*', '**') for n in found) or not found:
        get_logger('launch').info(f'Settings of this drone: {path}')
    else:
        get_logger('launch').warning(f'THE SETTINGS FILE {path} HAS NO EFFECT: its first line must be "depth_estimation_node:", the second one "  ros__parameters:"')


def launch_setup(context, *args, **kwargs):
    name_unknown_arguments(context)
    root = package_root()
    shared = LaunchConfiguration('params_file').perform(context)
    # settings of THIS drone (network, lens terms, its own masks, ...): a file that git does not track, so updates of the package keep it
    given = LaunchConfiguration('drone_params_file').perform(context)
    drone = given or os.path.join(root, 'config', 'calibration', 'drone_params.yaml')
    if given and not os.path.exists(given):
        raise RuntimeError(f'drone_params_file: {given} does not exist (leave the argument out if this drone has no settings of its own)')
    # WHICH VERSION FLIES (f10 | f9 | f8 | f7): the settings file of this drone, else the launch argument. The mask, the pace and the shared memory follow it
    network = str(entry(drone, 'network') or entry(shared, 'network') or LaunchConfiguration('network').perform(context))
    engine = str(entry(drone, 'engine_path') or entry(shared, 'engine_path') or '')      # (a certain engine file, for tests: the node goes by its name then)
    f9 = engine.endswith('_ops.plan') if engine else network in ('f9', 'f10')      # f10 has the same defaults here
    # defaults that depend on where the package lives; the parameter files below override them when they set the same keys
    defaults = {
        'models_dir': os.path.join(root, 'models'),   # model files and engines (the depth mode picks its engine there)
        # f9: the drone's own mask or none, never one mask for all drones: that left 6 to 22 % of the floor inside 4 m without points
        'body_mask_dir': body_mask_folder(root, LaunchConfiguration('body_mask').perform(context), [LaunchConfiguration('pointcloud_frame_id').perform(context), socket.gethostname()], f9),
    }
    # Calibration of this drone: the launch argument, else the package's config/calibration folder, else the calibration the fleet's
    # self-calibration deployed for the VIO (~/vio_calib/current). The lens terms that belong to it (flight_stiffness.env or lens_terms.env in the
    # same folder) are found by the node itself, for every one of these places
    chain = LaunchConfiguration('calibration_file').perform(context)
    local = os.path.join(root, 'config', 'calibration', 'kalibr_imucam_chain.yaml')
    vio = os.path.expanduser('~/vio_calib/current')
    if chain:
        defaults['calibration_file'] = chain
    elif os.path.exists(local) or not os.path.exists(os.path.join(vio, 'kalibr_imucam_chain.yaml')):
        defaults['calibration_file'] = local
    else:
        defaults['calibration_file'] = os.path.join(vio, 'kalibr_imucam_chain.yaml')
    params = [defaults, shared]
    if os.path.exists(drone):
        params.append(drone)
        tell_settings(drone)
    # depth mode (f7 | refine | refine4): set here from the launch argument; the parameter files do not set it (an entry under the
    # node's name in a parameter file would win over this value, as for pointcloud_frame_id; drone_params.yaml may, for one drone)
    params.append({'depth_mode': LaunchConfiguration('depth_mode').perform(context)})
    params.append({'network': network})
    # finer columns (auto | 1 | 2): the network's column rate on all four pairs (docs/how_it_works.md); auto (0 for the node) = 2 with
    # the networks f10, f9 and f8 in the modes f7 and refine, else 1
    columns = LaunchConfiguration('columns').perform(context)
    params.append({'columns': 0.0 if columns.lower() == 'auto' else float(columns)})
    # the engine of f9 and f10 (auto | true | false): the network with its own GPU kernels and the direct preprocessing (docs/engines.md)
    params.append({'fast_engine': LaunchConfiguration('fast_engine').perform(context)})
    # the safe cloud (true | false): untrusted pixels become points next to the surface they may belong to (docs/how_it_works.md)
    safe = LaunchConfiguration('safe_cloud').perform(context).strip().lower()
    if safe not in ('true', '1', 'on', 'yes', 'false', '0', 'off', 'no'):      # a typing error must not switch it off without a word
        raise RuntimeError(f'safe_cloud must be true or false, not {safe!r}')
    params.append({'safe_cloud': safe in ('true', '1', 'on', 'yes')})
    # the calibration alarm's row map (true | false): made on this flight and written next to the calibration file (docs/calibration_and_masks.md)
    row_map = LaunchConfiguration('write_row_map').perform(context).strip().lower()
    if row_map not in ('true', '1', 'on', 'yes', 'false', '0', 'off', 'no'):
        raise RuntimeError(f'write_row_map must be true or false, not {row_map!r}')
    params.append({'calibration_alarm_write_map': row_map in ('true', '1', 'on', 'yes')})
    params.append({'pointcloud_frame_id': LaunchConfiguration('pointcloud_frame_id').perform(context)})
    # at most so many clouds per second, for the map builder that reads them (README "Before you fly"); 0 = one for every set of images; auto = the node's
    # default for the network: 15 with f9 and f10, no limit with f8 and f7, which are slower than the cameras anyway
    rate = LaunchConfiguration('max_rate').perform(context).strip()
    if rate.lower() != 'auto':
        try:
            params.append({'max_rate': float(rate)})
        except ValueError:
            raise RuntimeError(f'max_rate must be auto or a number of clouds per second (0 = one for every set of images), not {rate!r}') from None
    # more shared memory for the node's clouds (docs/performance.md): a Fast DDS profile in the environment of this node only. A profile that the environment
    # already names is left alone, and so is a computer that is set to local traffic (ROS sets up the transports itself then)
    large = LaunchConfiguration('large_messages').perform(context).strip().lower()
    if large not in ('auto', 'true', '1', 'on', 'yes', 'false', '0', 'off', 'no'):
        raise RuntimeError(f'large_messages must be auto, true or false, not {large!r}')
    env = {}
    if (f9 if large == 'auto' else large in ('true', '1', 'on', 'yes')) and os.environ.get('ROS_LOCALHOST_ONLY', '0') != '1':
        env = {'FASTRTPS_DEFAULT_PROFILES_FILE': os.environ.get('FASTRTPS_DEFAULT_PROFILES_FILE') or os.path.join(root, 'config', 'fastdds_large_messages.xml')}
    return [Node(
        package='depth_estimation_ros2',
        executable='depth_estimation_node',
        name='depth_estimation_node',
        output='screen',
        emulate_tty=True,
        parameters=params,
        additional_env=env,
    )]


def generate_launch_description():
    share = get_package_share_directory('depth_estimation_ros2')
    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=os.path.join(share, 'config', PARAMS),
                              description='Parameter file of the depth node'),
        DeclareLaunchArgument('calibration_file', default_value='',
                              description='Camera chain of this drone (default: config/calibration/kalibr_imucam_chain.yaml, '
                                          'else ~/vio_calib/current/kalibr_imucam_chain.yaml)'),
        DeclareLaunchArgument('body_mask', default_value='auto',
                              description="What hides the drone's own parts in the pictures: own (the drone's own mask, config/calibration/body_masks/<drone>, "
                                          "else the package's, config/body_masks/<drone>, else none) | none | the name of a folder there | a path; "
                                          'the common mask fleet hides 4 to 9 % of the view as well. auto = own with the networks f10 and f9, fleet with f8 and f7 '
                                          '(docs/calibration_and_masks.md)'),
        DeclareLaunchArgument('depth_mode', default_value='refine',
                              description='f7 (the network alone) | refine (+ the refinement stage, the fleet setting) | refine4 '
                                          '(+ refinement 4) (docs/how_it_works.md)'),
        DeclareLaunchArgument('network', default_value='f10',
                              description='WHICH VERSION FLIES: f10 (2026-12-24, THE DEFAULT since then: other drones and small things at their right distance, up to 25 clouds per second, NOT FLOWN YET) | '
                                          'f9 (2026-12-23: up to 30 clouds per second, not flown yet) | '
                                          'f8 (2026-12-21, the default until 2026-12-24: about 15) | f7 (the first network, synthetic training only). f8 and f7 give the clouds of the version of '
                                          '2026-12-21. An entry in the settings file of the drone wins (docs/changes.md)'),
        DeclareLaunchArgument('safe_cloud', default_value='true',
                              description='true: a pixel the network measured without trust still gives a point, at the nearest '
                                          'continuation of the trusted surfaces within 3.6 deg of it, so a map that clears directions without '
                                          'points keeps what the network is unsure about; false: only trusted pixels give points; for comparisons '
                                          'on the ground, not for flights (docs/how_it_works.md)'),
        DeclareLaunchArgument('fast_engine', default_value='auto',
                              description='auto | true | false, for the networks f9 and f10, which run on an engine with its own GPU kernels. If it cannot run here: '
                                          'auto = the log says why and network f8 takes over, true = the node stops. false: it is not even tried '
                                          '(docs/engines.md)'),
        DeclareLaunchArgument('columns', default_value='auto',
                              description='auto | 1 | 2: the network at this multiple of the column rate on all four pairs. 2 finds '
                                          'narrower obstacles; f8 does about 15 instead of 25 clouds per second with it on an Orin NX at 612 MHz, f9 and f10 exist for 2 only. '
                                          'auto = 2 with the networks f10, f9 and f8 in the modes f7 and refine, else 1 '
                                          '(docs/how_it_works.md)'),
        DeclareLaunchArgument('max_rate', default_value='auto',
                              description='auto = 15 with the networks f9 and f10, no limit with f8 and f7 (they are slower than the cameras anyway). A number: '
                                          'at most so many clouds per second, evenly spaced (of 30 image sets per second every second one with 15), until '
                                          'the map builder says that its fault is cured (docs/map_builder.md) and has shown that it keeps up with one for every image set, '
                                          'and again when it falls behind (max_rate_auto: true in the parameter file, the default). The others are left out before they are decoded. '
                                          '0: a cloud for every image set, whatever the map builder does (README "Before you fly")'),
        DeclareLaunchArgument('large_messages', default_value='auto',
                              description='auto = true with the networks f9 and f10, else false. true: 16 MB of shared memory instead of 512 KB for the clouds the node sends (one has about 3 MB), through '
                                          'config/fastdds_large_messages.xml: without it more than a quarter of the clouds can come 10 ms late when other programs are busy '
                                          '(docs/performance.md)'),
        DeclareLaunchArgument('write_row_map', default_value='false',
                              description='true: for ONE flight right after a new calibration: the node writes the row map of its calibration alarm next to the '
                                          'calibration file (docs/calibration_and_masks.md)'),
        DeclareLaunchArgument('drone_params_file', default_value='',
                              description='Optional per-drone parameter file (default: config/calibration/drone_params.yaml if it exists)'),
        DeclareLaunchArgument('pointcloud_frame_id', default_value='drone_centroid',
                              description='Frame of the published point clouds (the drone body frame)'),
        OpaqueFunction(function=launch_setup),
    ])

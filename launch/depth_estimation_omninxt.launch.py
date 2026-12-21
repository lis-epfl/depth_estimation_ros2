import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

PARAMS = 'depth_omninxt_params.yaml'


def package_root():
    """The package's source folder when the workspace was built with --symlink-install (files added after the build, such as the
    TensorRT engine and the drone's calibration, are then found without rebuilding); otherwise the installed share folder."""
    share = get_package_share_directory('depth_estimation_ros2')
    return os.path.dirname(os.path.dirname(os.path.realpath(os.path.join(share, 'config', PARAMS))))


def launch_setup(context, *args, **kwargs):
    root = package_root()
    # defaults that depend on where the package lives; the parameter files below override them when they set the same keys
    defaults = {
        'models_dir': os.path.join(root, 'models'),   # model files and engines (the depth mode picks its engine there)
        'body_mask_dir': os.path.join(root, 'config', 'body_masks', 'fleet'),
    }
    # Calibration of this drone: the launch argument, else the package's config/calibration folder, else the calibration the fleet's
    # self-calibration deployed for the VIO (~/vio_calib/current, with its lens terms in flight_stiffness.env)
    chain = LaunchConfiguration('calibration_file').perform(context)
    local = os.path.join(root, 'config', 'calibration', 'kalibr_imucam_chain.yaml')
    vio = os.path.expanduser('~/vio_calib/current')
    if chain:
        defaults['calibration_file'] = chain
    elif os.path.exists(local) or not os.path.exists(os.path.join(vio, 'kalibr_imucam_chain.yaml')):
        defaults['calibration_file'] = local
    else:
        defaults['calibration_file'] = os.path.join(vio, 'kalibr_imucam_chain.yaml')
        if os.path.exists(os.path.join(vio, 'flight_stiffness.env')):
            defaults['lens_terms_file'] = os.path.join(vio, 'flight_stiffness.env')
    params = [defaults, LaunchConfiguration('params_file').perform(context)]
    # settings of THIS drone (lens terms, its own masks, ...): a file that git does not track, so updates of the package keep it
    drone = LaunchConfiguration('drone_params_file').perform(context) or os.path.join(root, 'config', 'calibration', 'drone_params.yaml')
    if os.path.exists(drone):
        params.append(drone)
    # depth mode (f7 | refine | refine4): set here from the launch argument; the parameter files do not set it (an entry under the
    # node's name in a parameter file would win over this value, as for pointcloud_frame_id; drone_params.yaml may, for one drone)
    params.append({'depth_mode': LaunchConfiguration('depth_mode').perform(context)})
    # which weights (f7 | f8): from the launch argument, like depth_mode (a parameter file entry under the node's name would win)
    params.append({'network': LaunchConfiguration('network').perform(context)})
    # finer columns (auto | 1 | 2): the network's column rate on all four pairs (README "Finer columns"); auto (0 for the node) = 2 with
    # network f8 in the modes f7 and refine, else 1
    columns = LaunchConfiguration('columns').perform(context)
    params.append({'columns': 0.0 if columns.lower() == 'auto' else float(columns)})
    # the safe cloud (true | false): untrusted pixels become points next to the surface they may belong to (README "Safe cloud")
    params.append({'safe_cloud': LaunchConfiguration('safe_cloud').perform(context).lower() in ('true', '1', 'on', 'yes')})
    params.append({'pointcloud_frame_id': LaunchConfiguration('pointcloud_frame_id').perform(context)})
    return [Node(
        package='depth_estimation_ros2',
        executable='depth_estimation_node',
        name='depth_estimation_node',
        output='screen',
        emulate_tty=True,
        parameters=params,
    )]


def generate_launch_description():
    share = get_package_share_directory('depth_estimation_ros2')
    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=os.path.join(share, 'config', PARAMS),
                              description='Parameter file of the depth node'),
        DeclareLaunchArgument('calibration_file', default_value='',
                              description='Camera chain of this drone (default: config/calibration/kalibr_imucam_chain.yaml, '
                                          'else ~/vio_calib/current/kalibr_imucam_chain.yaml)'),
        DeclareLaunchArgument('depth_mode', default_value='refine',
                              description='f7 (the network alone) | refine (+ the refinement stage, the fleet setting) | refine4 '
                                          '(+ refinement 4) (README "Modes")'),
        DeclareLaunchArgument('network', default_value='f8',
                              description='f8 (trained with real images; the default since 2026-12-21) | f7 (the first network, '
                                          'synthetic training only) (README "Networks")'),
        DeclareLaunchArgument('safe_cloud', default_value='true',
                              description='true: every pixel the network measured without trust still gives a point, at the nearest '
                                          'continuation of the trusted surfaces around it, so a map that clears directions without '
                                          'points keeps what the network is unsure about; false: only trusted pixels give points '
                                          '(README "Safe cloud")'),
        DeclareLaunchArgument('columns', default_value='auto',
                              description='auto | 1 | 2: the network at this multiple of the column rate on all four pairs. 2 finds '
                                          'narrower obstacles at a lower rate (about 15 clouds per second on an Orin NX at 612 MHz '
                                          'instead of 25). auto = 2 with network f8 in the modes f7 and refine, else 1 '
                                          '(README "Finer columns")'),
        DeclareLaunchArgument('drone_params_file', default_value='',
                              description='Optional per-drone parameter file (default: config/calibration/drone_params.yaml if it exists)'),
        DeclareLaunchArgument('pointcloud_frame_id', default_value='drone_centroid',
                              description='Frame of the published point clouds (the drone body frame)'),
        OpaqueFunction(function=launch_setup),
    ])

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    config = os.path.join(get_package_share_directory('truck_navigation'), 'config', 'nav2.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('fixture', default_value='false'),
        DeclareLaunchArgument('port', default_value='15100'),
        DeclareLaunchArgument('auto_equipment', default_value='true'),
        DeclareLaunchArgument('cycles', default_value='10'),
        DeclareLaunchArgument('autostart', default_value='true'),
        DeclareLaunchArgument('output_dir', default_value='/tmp/truck_control'),
        Node(package='nav2_planner', executable='planner_server', name='planner_server',
             output='screen', parameters=[config]),
        Node(package='truck_unity_bridge', executable='gateway', output='screen', respawn=True, respawn_delay=.2, parameters=[{
                 'port': ParameterValue(LaunchConfiguration('port'), value_type=int)}]),
        Node(package='truck_navigation', executable='fleet', output='screen', parameters=[{
            'use_sim_time': True,
            'fixture': ParameterValue(LaunchConfiguration('fixture'), value_type=bool),
            'fixture_auto_equipment': ParameterValue(LaunchConfiguration('auto_equipment'), value_type=bool),
            'cycles': ParameterValue(LaunchConfiguration('cycles'), value_type=int),
            'autostart': ParameterValue(LaunchConfiguration('autostart'), value_type=bool),
            'output_dir': LaunchConfiguration('output_dir'),
        }]),
    ])

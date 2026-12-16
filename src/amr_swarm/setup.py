from setuptools import find_packages, setup

package_name = "amr_swarm"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", ["launch/demo.launch.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="amr_simulator",
    maintainer_email="noreply@example.com",
    description="Coordination stack of the iw.hub AMR swarm demo.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={"console_scripts": [
        "mock_sim = amr_swarm.nodes.mock_sim:main",
        "robot_agent = amr_swarm.nodes.robot_agent:main",
        "warehouse_manager = amr_swarm.nodes.warehouse_manager:main",
        "fleet_planner = amr_swarm.nodes.fleet_planner:main",
        "fleet_monitor = amr_swarm.nodes.fleet_monitor:main",
    ]},
)

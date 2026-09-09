from setuptools import find_packages, setup

package_name = "meridian_geotracker"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", ["launch/geotracker.launch.py"]),
    ],
    install_requires=["setuptools", "numpy", "scipy"],
    zip_safe=True,
    maintainer="yeonwoo",
    maintainer_email="ruby040409@gmail.com",
    description="Geometric Tracker: tracklet_id assignment and CLIP keyframe gating.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "geotracker_node = meridian_geotracker.geotracker_node:main",
        ],
    },
)

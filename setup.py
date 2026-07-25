from setuptools import setup

package_name = 'meridian_geotracker'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='blu-y',
    maintainer_email='a_o@kakao.com',
    description='Meridian geometry tracker: joins 3D instances with embeddings and maintains rolling-window tracklets.',
    license='TODO',
    entry_points={
        'console_scripts': [
            'geotracker_node = meridian_geotracker.geotracker_node:main',
        ],
    },
)

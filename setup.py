from setuptools import setup, find_namespace_packages

with open("requirements.txt") as f:
    requirements = f.read().splitlines()

setup(
    name="steb",
    version="0.1.0",
    # Namespace discovery, because steb/cli, steb/loaders and most dataset
    # folders have no __init__.py and would be left out of the wheel otherwise.
    packages=find_namespace_packages(
        include=["steb", "steb.*"],
        exclude=["*.__pycache__", "*.__pycache__.*"],
    ),
    # Dataset configs, resources and scoring/boards/*.yaml, read at runtime.
    package_data={"": ["*.json", "*.yaml"]},
    python_requires=">=3.11",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "steb = steb.cli.run:main",
        ],
    },
)

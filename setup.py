from setuptools import setup, find_namespace_packages

with open("requirements.txt") as f:
    requirements = f.read().splitlines()

with open("README.md", encoding="utf-8") as f:
    readme = f.read()

setup(
    name="steb",
    version="1.0.0",
    description="STEB: Style Text Embedding Benchmark",
    long_description=readme,
    long_description_content_type="text/markdown",
    author="Rafael A. Rivera Soto, Anna Wegmann, Cristina Aggazzotti",
    license="Apache-2.0",
    url="https://github.com/rrivera1849/STEB",
    project_urls={
        "Documentation": "https://rrivera1849.github.io/STEB/",
        "Leaderboard": "https://huggingface.co/spaces/steb-benchmark/steb-leaderboard",
        "Paper": "https://aclanthology.org/2026.emnlp-main.572/",
    },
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

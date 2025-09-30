from setuptools import setup, find_packages

setup(
    name="codejudge",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.30.0",
        "tqdm>=4.65.0",
        "openai>=0.27.0",
    ],
    author="Your Name",
    description="A framework for evaluating code generation models",
    python_requires=">=3.8",
)

from setuptools import setup, find_packages

setup(
    name="tensor-lens-ryan-vo",
    version="1.11.0",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    install_requires=[
        "fastapi>=0.115.0",
        "uvicorn[standard]>=0.31.0",
        "pydantic>=2.9.0",
        "pydantic-settings>=2.5.0",
        "sqlalchemy>=2.0.35",
        "httpx>=0.27.2",
        "python-jose[cryptography]>=3.3.0",
        "numpy>=1.26.4",
    ],
    python_requires=">=3.12",
)

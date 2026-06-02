from pathlib import Path

from setuptools import find_packages, setup


ROOT = Path(__file__).resolve().parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
REQUIREMENTS = [
    line.strip()
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    if line.strip() and not line.strip().startswith("#")
]


setup(
    name="isee-serl",
    version="0.1.0",
    description="Piper data collection and SERL training toolkit adapted to the hil-serl workflow.",
    long_description=README,
    long_description_content_type="text/markdown",
    author="isee-serl",
    license="MIT",
    packages=find_packages(include=["piper", "piper.*", "serl_piper", "serl_piper.*"]),
    py_modules=[
        "Camera_Module",
        "collect_piper_demos",
        "record_demos",
        "replay_buffer",
        "train_piper",
        "train_rlpd",
        "teleop_piper_spacemouse",
    ],
    include_package_data=True,
    install_requires=REQUIREMENTS,
    entry_points={
        "console_scripts": [
            "isee-serl-collect=collect_piper_demos:main",
            "isee-serl-record-demos=record_demos:main",
            "isee-serl-train-piper=train_piper:main",
            "isee-serl-train-rlpd=train_rlpd:main",
        ]
    },
    python_requires=">=3.10",
    zip_safe=False,
)

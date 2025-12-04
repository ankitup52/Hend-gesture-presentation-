from setuptools import setup, find_packages

setup(
    name="hand-gesture-presentation",
    version="1.0.0",
    packages=find_packages(),
    install_requires=[
        "opencv-python>=4.8.1.78",
        "mediapipe>=0.10.9",
        "tensorflow>=2.13.0",
        "numpy>=1.24.3",
        "scikit-learn>=1.3.0",
        "pyautogui>=0.9.54",
        "python-pptx>=0.6.21",
        "pygame>=2.5.1",
        "matplotlib>=3.7.2",
        "PyYAML>=6.0"
    ],
    author="Your Name",
    description="Hand Gesture Controlled Presentation System using Machine Learning",
    python_requires=">=3.8",
)

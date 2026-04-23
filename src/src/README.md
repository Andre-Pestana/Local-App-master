# Biomarker Detection

This project includes a local PyQT5 application and the analysis files written in Python.

The local app allows the real-time visualization of the user video and the metrics being extracted. The metrics extracted are the heart rate, heart rate variability, head movement and blink frequency.

In the src/ folder the files are responsible for video processing, database management and biomarker analysis.


## Get Started

### Prerequisites
**1. Download VSCode**

Open https://code.visualstudio.com/docs/ and follow the 6 steps in the **Installation** section. VSCode is an IDE that provides the environment to develop your project: write code in Python, run Terminal commands, select files and folders, etc..

**2. Obtain the project folder**

- Open the terminal (default Command Prompt) and go to the location you want to set your project directory
```bash
cd ~/pathToProjectDir
```

- Clone the repository, which means to make a copy from the remote server to your local environment. You'll then have the project code available in your laptop. 
```bash
git clone https://github.com/GuberXZ/Local-App
```
- If you have already cloned the repository, or have downloaded the project folder, you can update the code to the latest version by running the following command inside the project directory:
```bash 
git pull origin main
``` 
**3. Verify that you have the necessary static files**
The project requires some static files to run correctly. These files are located in the `static/` folder of the project. If you cloned the repository, these files should already be present. 

### Installation

**1. Install Python**

A recommended way to install Python is to use the [Anaconda distribution](https://www.anaconda.com/products/distribution), which includes Python, the conda package manager, and many useful libraries for data science and machine learning, with the added benefit of an easy-to-use environment management system. If you want to have higher package management capabilities, you can also install the [Miniconda distribution](https://docs.conda.io/en/latest/miniconda.html), which is a minimal installer for conda.

To run the project, you need to have Python 3.8 or higher installed on your machine. You can also download it from the [official Python website](https://www.python.org/downloads/). Due to package compatibility issues, the lastest version of Python that can be used is Python 3.11. 

It should be noted that the preference is to use the Anaconda distribution, as it simplifies the package management and deployment process.

**2. Set a virtual environment**

The virtual environment allows maintaining the dependencies isolated from other projects and makes it easier to share code with others, as it guarantees people are using the same package versions.
First you have to create the environment. Then, every time you develop you activate the environment and when you stop developing you deactivate the environment. 
There are two ways to create a virtual environment, one using the built-in Python module `venv` and another using the `conda` package manager. 

**Using conda:**
- Open the terminal and go to project directory
```bash
cd ~/pathToProjectDir
```

- Create a virtual environment
```bash
conda create --name myenv python=3.11
```
Possible errors:
"'conda' is not recognized as an internal or external command,
operable program or batch file." 
--> Add the anaconda folders to your system’s `PATH` environment variable

- Activate the environment.
```bash
conda activate myenv
```

- Deactivate the environment.
```bash
conda deactivate
```

**3. Install the packages**

Use the package manager `conda` to install the required packages. The `requirements_py311_<your-system>.txt` file contains all the necessary packages for the project. Choose 'i386' or 'win64' according to your operating system.

```bash
conda install --file requirements.txt
```

If you are using the `venv` module, you can install the packages using `pip`:

```bash
pip install -r requirements.txt
```

Another option is to create the virtual environment with all necessary packages, using the conda definition file `environment_win64.yml` which contains all necessary packages and channels for the project, assuming 'win64' operating system.

```bash
conda myenv create -f environment.yml
```

**3.1 Debugging**

If you encounter any issues with the package installation, you can try to install the packages individually without specifying the version. This can help to avoid compatibility issues with specific versions of the packages and ensure that the latest compatible versions are installed.

If you are not using the Anaconda distribution, you can also use the `pip` to install the most recent version or go to the [Anaconda Cloud](https://anaconda.org/) to search for the package and install it using `conda install <channel>::<package>`. 

**Example:**
```bash
conda install conda-forge::dlib
```

**4. Setup the virtual microphone for teleconsultation audio**

Go to the [VB-Audio Software website](https://vb-audio.com/Cable/) and download the VB-Cable driver. Follow the instructions to install the driver. 

On Windows (11), go to System Settings → Sound → Volume mixer and set the output device of the meeting software to the VB-Cable input and the input device of the meeting software to the VB-Cable output. 

In a use case with Zoom, one should set up the speaker as the VB-Cable and, to hear the audio of the speaker one can use the Windows functionality of [listening to a specific microphone](https://windowsreport.com/windows-11-listen-to-microphone/).

On Mac, there is no default way to route audio from one application to another. One can use one of the multiple different paid applications (Audio Hijack, SoundSource and Soundcontrol) to use a specific audio device as an input and output device for each application. The present solution seems to be to set the overall system audio to the VB-Cable and not use other applications that require audio during the meeting.

**5. Run the program**

- Run the main file
```bash
python src/main_block.py
```

- If you have access to the executable file, you can run the program by double-clicking on the `main_block.exe` (Windows) or `main_block.app` (Mac) file in the project folder.

## Authors
The video analysis section of this project was developed by [Diogo Ramalho](https://github.com/diogoalexandreramalho), Pedro Constantino and Vasco Duarte.

The audio analysis section was developed by João Monteiro.
# Module 1: Launch and Verify Your Environment

## Overview
In this module, you will launch your AWS SageMaker Studio environment and run a verification check to ensure everything is configured correctly. This module assumes you have already completed all the steps in the main [BEFORE_YOU_BEGIN.md](../BEFORE_YOU_BEGIN.md) guide.

**Time:** 15 minutes  
**Cost:** No additional cost

## Prerequisites
- ✅ **Crucial:** All steps in [BEFORE_YOU_BEGIN.md](../BEFORE_YOU_BEGIN.md) must be completed.

## Topics Covered
- Launching SageMaker Studio
- Cloning the workshop repository
- Running the automated environment setup

## Step 1: Launch SageMaker Studio

1.  **Navigate to the SageMaker Console**
    - 🔗 [SageMaker Studio Console](https://console.aws.amazon.com/sagemaker/home#/studio)

2.  **Select Your Domain and User**
    - Find the SageMaker Domain you created during the `BEFORE_YOU_BEGIN` setup.
    - Select your user profile.

3.  **Launch Studio**
    - Click **Launch** and select **Studio**.
    - The SageMaker Studio environment will open in a new browser tab. This can take 2-3 minutes on the first launch.

## Step 2: Clone the Workshop Repository

Once Studio has launched, you need to clone the workshop repository.

1.  **Open a System Terminal**
    - In the Studio Launcher tab, click **System terminal**.

2.  **Clone the Repository**
    - In the terminal, run the following command:
    ```bash
    git clone [https://github.com/aws-samples/finetuning-small-vlms-with-synthetic-data.git](https://github.com/aws-samples/finetuning-small-vlms-with-synthetic-data.git)
    ```
    - This will create a new directory named `finetuning-small-vlms-with-synthetic-data` in your Studio file browser.

## Step 3: Run the Automated Setup

The workshop includes an automated script that handles all necessary setup, including path configuration, dependency installation, and sample data generation.

1.  **Navigate to the Notebooks Directory**
    - In the Studio file browser on the left, open the `finetuning-small-vlms-with-synthetic-data` directory, then open the `notebooks` directory.

2.  **Open Any Workshop Notebook**
    - Double-click on either `quick-poc.ipynb` or `production-pipeline.ipynb` to open it.

3.  **Run the Initialization Cell**
    - The very first cell in the notebook is labeled **"CELL 1: WORKSHOP INITIALIZATION"**.
    - Run this cell by selecting it and clicking the **▶** button in the toolbar.

4.  **Verify the Output**
    - The cell will print its progress as it sets up paths, installs dependencies from [requirements.txt](cci:7://file:///c:/Users/derickgt/CascadeProjects/finetuning-small-vlms-synthetic-data/requirements.txt:0:0-0:0), and generates sample data.
    - The entire process should take about 5-10 minutes, with most of the time spent on installing Python packages.
    - When it's finished, you will see the final output: **`✅ INITIALIZATION COMPLETE`**.

## Validation

If the initialization cell completes successfully, your environment is fully configured and ready for the workshop. All required Python packages have been installed, and the sample dataset is ready for use.

## Troubleshooting

- **Issue:** `git` command not found.
  - **Solution:** Ensure you are running the `git clone` command inside the SageMaker Studio **System terminal**, not your local computer's terminal.

- **Issue:** Initialization cell fails with a `FileNotFoundError`.
  - **Solution:** Make sure you have cloned the repository correctly and are running the notebook from within the `notebooks` directory.

- **Issue:** Initialization cell fails while installing dependencies.
  - **Solution:** Check the error message in the cell output. It may be a temporary network issue. Try restarting the kernel and running the cell again.

## Next Steps

Your environment is now ready! You can proceed with either of the workshop paths:

- **Path A: Notebooks** - Start with `quick-poc.ipynb` for a fast, end-to-end demonstration.
- **Path B: Educational Modules** - Proceed to [Module 2: Dataset Preparation](module-2-dataset-preparation.md) for a deeper, step-by-step guide.
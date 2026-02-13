# Python ML Development Environment with Docker

This environment provides a complete Python data science and machine learning setup using Docker.

## What's Included

- **Python 3.11**
- **NumPy** - Numerical computing
- **Pandas** - Data manipulation and analysis
- **Matplotlib** - Data visualization
- **TensorFlow** - Deep learning framework
- **Keras** - High-level neural networks API
- **Jupyter** - Interactive notebooks
- **Scikit-learn** - Machine learning tools
- **Seaborn** - Statistical data visualization

## Getting Started

### Option 1: Use with VS Code DevContainer (Recommended)

1. Install VS Code and the "Dev Containers" extension
2. Open this folder in VS Code
3. Click "Reopen in Container" when prompted (or press F1 and select "Dev Containers: Reopen in Container")
4. VS Code will build the container and set up everything automatically

### Option 2: Use with Docker Compose

```bash
# Build and start the container
docker-compose up -d

# Access the container
docker-compose exec python-ml bash

# Stop the container
docker-compose down
```

### Option 3: Use Docker directly

```bash
# Build the image
docker build -t python-ml .

# Run the container
docker run -it -v ${PWD}:/workspace -p 8888:8888 -p 6006:6006 python-ml
```

## Verify Installation

Run the verification script:

```bash
python verify_setup.py
```

## Using Jupyter

Start Jupyter Lab:

```bash
jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root
```

Then open http://localhost:8888 in your browser.

## Project Structure

```
.
├── .devcontainer/
│   └── devcontainer.json    # VS Code DevContainer configuration
├── Dockerfile               # Docker image definition
├── docker-compose.yml       # Docker Compose configuration
├── requirements.txt         # Python dependencies
├── .dockerignore           # Files to exclude from Docker builds
└── verify_setup.py         # Environment verification script
```

## Adding More Packages

1. Add the package to `requirements.txt`
2. Rebuild the container:
   - DevContainer: F1 → "Dev Containers: Rebuild Container"
   - Docker Compose: `docker-compose build`
   - Or install directly: `pip install <package>`

## Tips

- Your code in the workspace folder is automatically synced with the container
- Python packages are cached in a Docker volume for faster rebuilds
- Port 8888 is for Jupyter, port 6006 is for TensorBoard
- Use the integrated VS Code terminal to run Python scripts

## Common Commands

```bash
# Run a Python script
python your_script.py

# Start Python interactive shell
python

# Install additional packages
pip install package-name

# List installed packages
pip list

# Run Jupyter notebook
jupyter notebook --ip=0.0.0.0 --allow-root
```

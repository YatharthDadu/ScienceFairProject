Gemini said
This project is an end-to-end deep learning pipeline designed to map, segment, and forecast urban concrete density to help mitigate the Urban Heat Island (UHI) effect. Currently, city planners rely on manual censuses to track urban sprawl, which can take over a year of human labor. This system automates that process by integrating high-resolution Esri ArcGIS satellite imagery with a custom-trained U-Net encoder-decoder architecture. Built using PyTorch, Fastai, NumPy, and Matplotlib, the model utilizes a 34-layer ResNet34 backbone to optimize feature extraction without causing latency bottlenecks. By leveraging this tech stack, the pipeline maps a city's current concrete footprint in roughly 28 seconds, converting raw RGB satellite tiles into high-resolution binary masks of impervious concrete versus natural terrain with an accuracy of 0.89 IoU.

To handle edge cases where standard convolutional neural networks suffer from spectral confusion—such as mistaking beige agricultural dirt for beige concrete—the pipeline integrates a custom OpenCV deterministic texture calibration algorithm. If the calculated pixel variance is σ<45, this deterministic logic overrides the probabilistic AI, successfully ignoring the dirt and significantly reducing false positives. The system then pipes this refined density output directly into a Logistic Growth differential equation:  
dt
dP
​
 =rP(1− 
K
P
​
 ). With the carrying capacity set to K=100, the software generates realistic S-Curve predictions of future urban sprawl, allowing planners to see exactly what year a city will cross the critical 60% urban density threshold so they can proactively implement sustainable zoning.

To run the interactive dashboard, users can clone the repository to a local machine and install the required dependencies: PyTorch, Torchvision, NumPy, Matplotlib, ipywidgets, and opencv-python. While standard CPU execution is supported, a CUDA-enabled GPU is highly recommended to achieve the optimal 28-second inference speed. Once the environment is set up via the Nominatim API for geocoding, users can open the Jupyter Notebook, run all cells sequentially, and use the IPython widget UI to launch live satellite analyses across diverse global cities.

Developed by Yatharth and Debyash, the project does have a few known limitations inherent to optical sensors. Areas with extreme tree cover can obscure the concrete below (canopy occlusion), and mega-skyscrapers in ultra-dense cities can cast large shadows that the AI classifies as non-concrete (shadow occlusion). Future iterations of this system aim to solve these domain shifts by integrating SAR (Synthetic Aperture Radar) or LiDAR data to penetrate tree canopies and bypass optical shadows for a flawless spatial footprint.

# CNN Intermediate Activations Visualizer
Hugging Face Space to display a visualization of activations as an image passes through a convolutional neural network. Utilizes Keras for handling the model and Gradio for the UI.

<br>

Try it out! You may need to restart the space if it is asleep: https://huggingface.co/spaces/cameron-d/CNN_Intermediate_Activations_Visualizer

<br>

Code adapted from: https://deeplearningwithpython.io/chapters/chapter10_interpreting-what-convnets-learn/#visualizing-intermediate-activations


Model is trained on a subset of kaggle's dogs vs cats dataset: https://www.kaggle.com/c/dogs-vs-cats/data


![Visualization Example](images/gradio_UI.png)



## To run locally:
Clone the repo and run ```pip install -r requirements.txt```

Run app.py

A link in the terminal will appear. Click that to open the Gradio UI in a browser.
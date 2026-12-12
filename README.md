# Dogs vs. Cats Classification — Task 2

A beginner-level Keras CNN project for binary image classification, with lazy batch generation, train-only augmentation, validation curves, confusion matrix, saved model, notebook and tests. This is a separate revision of the earlier dogs/cats exercise, with a smaller global-average-pooling CNN, newly seeded sample dataset, new training run and additional tests.

## Dataset and limitations

The intended photo dataset is [Microsoft Cats and Dogs / PetImages](https://www.microsoft.com/en-us/download/details.aspx?id=54765), also described in the [Keras example](https://keras.io/examples/vision/image_classification_from_scratch/). Download was unavailable (DNS resolution failed). Extract the official archive locally into `data/PetImages/Cat` and `data/PetImages/Dog`. No photo images are redistributed here. The bundled `data/demo` consists of 200 original generated cartoon illustrations, one exact duplicate and one deliberately broken file. The classes differ in the geometric shapes of their ears/muzzles. They are not photographs, and perfect demo performance is not proof of real image classification. The dataset generator is `make_demo.py`.

## Setup and execution

Use Python 3.11 or 3.12 in a fresh environment. For Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:KERAS_BACKEND="tensorflow"
```

TensorFlow was unavailable in the execution environment. Keras 3.13.2 with PyTorch 2.10.0 CPU and Python 3.13.5 was verified. Alternatively install `requirements-torch.txt` and set `KERAS_BACKEND=torch` (PowerShell: `$env:KERAS_BACKEND="torch"`). The backend is selected before importing Keras. Restart the notebook kernel if changing it. The TensorFlow path is provided but not tested here; retrain locally on the desired backend.

### Demonstration

```bash
python train.py --demo --epochs 8 --batch-size 16
python predict.py --model outputs/demo/cats_dogs.keras --image data/demo/Cat/0083.png
python -m unittest discover -s tests -v
jupyter notebook
```

Open `dogs_cats_cnn.ipynb` and run all cells. Demo results are written to `outputs/demo`. For the real dataset:

```bash
python train.py --data data/PetImages --epochs 12 --batch-size 32
python predict.py --model outputs/real/cats_dogs.keras --image path/to/photo.jpg
```

In the notebook set `DEMO = False` to train the photo model. Keep raw data and large real-model outputs out of Git unless distribution rights and size constraints allow it. Do not load untrusted models.

## Architecture and methodology

1. Decode image files with Pillow, apply EXIF orientation, convert RGB, reject unreadable or tiny files. Remove exact decoded-image duplicates and conflicting labels before splitting.
2. Stratified 70/15/15 train/validation/test split (seed 73). Near duplicates and repeated animals in photos require additional independent evaluation.
3. Lazy Keras `PyDataset` produces RGB batches resized to 64x64. Training batch order is shuffled; validation/test order is fixed.
4. CNN: rescale to [0,1]; random horizontal flip, rotation, zoom and contrast during training only; Conv2D 16/32/64 with ReLU, MaxPooling2D after each; global average pooling; Dense(64), Dropout(0.25), Dense(1, sigmoid). 27,809 trainable parameters. Adam 0.001, binary cross-entropy. Early stopping monitors validation loss and restores best weights. Test images do not participate in model fitting or early stopping.
5. Evaluate held-out data with threshold 0.5, accuracy, macro F1, class metrics and confusion matrix. Model outputs are uncalibrated scores, not guarantees; the classifier forces Cat or Dog even for unsupported image categories.

## Executed results (synthetic illustrations only)

| Metric | Value |
|---|---:|
| Raw / valid files | 202 / 200 |
| Rejected invalid / duplicate files | 1 / 1 |
| Train / validation / test | 140 / 30 / 30 |
| Epochs | 8 |
| Final training accuracy | 98.57% |
| Final validation accuracy | 93.33% |
| Held-out test accuracy | 100% (30/30) |
| Macro F1 | 1.0000 |
| Automated tests | 9 passed |

The last epoch's validation loss was 0.3346. Test accuracy is higher than validation accuracy on this small, easy artificial set; that should not be generalized. Actual photo performance is pending. Software checks include missing directory, invalid image, exact duplicates, conflicting labels, split disjointness, generator shape, partial batches, model output and saved-model inference. Library deprecation warnings appeared but tests passed.

### Screenshots and evaluation

![Accuracy and validation curves](outputs/demo/02_accuracy_curves.png)
![Loss curves](outputs/demo/03_loss_curves.png)
![Confusion matrix](outputs/demo/04_confusion_matrix.png)
![Held-out prediction examples](outputs/demo/06_prediction_examples.png)

Additional CSVs: splits, training history, test predictions, classification report; JSON metrics and cleaning log; model summary and test log. The notebook has executed outputs.

## GitHub submission

Create a public repository called `dogs-cats-cnn-task2`, then from this folder:

```bash
git init
git add .
git commit -m "Dogs vs Cats CNN classification"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/dogs-cats-cnn-task2.git
git push -u origin main
```

Replace `YOUR_USERNAME`. Verify the photo dataset evaluation, update README metrics and upload permitted screenshots. The repository has not been published.

## References

- https://keras.io/examples/vision/image_classification_from_scratch/
- https://keras.io/getting_started/
- https://www.tensorflow.org/datasets/catalog/cats_vs_dogs
- https://scikit-learn.org/stable/modules/model_evaluation.html
- https://docs.github.com/en/get-started

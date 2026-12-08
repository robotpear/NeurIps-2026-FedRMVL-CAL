DATASET_CONFIGS = {
    "Cifar10_all": {
        "display_name": "Cifar10_all",
        "data_path": "datasets/Cifar10_all",
        "classnum": 10,
        "dims": [65, 512, 324, 59],
        "train_bs": 10000,
        "test_bs": 10000,
    },
    "Caltech101-20": {
        "display_name": "CAL",
        "data_path": "datasets/Caltech101-20",
        "classnum": 20,
        "dims": [48, 40, 254, 1984, 512, 928],
        "train_bs": 400,
        "test_bs": 477,
    },
    "AwA": {
        "display_name": "AWA",
        "data_path": "datasets/AwA",
        "classnum": 50,
        "dims": [2688, 2000, 252, 2000, 2000, 2000],
        "train_bs": 20000,
        "test_bs": 6095,
    },
    "handwritten_6views": {
        "display_name": "HW",
        "data_path": "datasets/handwritten_6views",
        "classnum": 10,
        "dims": [240, 76, 216, 47, 64, 6],
        "train_bs": 600,
        "test_bs": 400,
    },
    "MNIST2": {
        "display_name": "MNIST2",
        "data_path": "datasets/MNIST2",
        "classnum": 10,
        "dims": [342, 1024, 64],
        "train_bs": 20000,
        "test_bs": 12000,
    },
    "NUSWIDEOBJ": {
        "display_name": "NUSWIDEOBJ",
        "data_path": "datasets/NUSWIDEOBJ",
        "classnum": 31,
        "dims": [65, 226, 145, 74, 129],
        "train_bs": 10000,
        "test_bs": 6000,
    },
    "PIE": {
        "display_name": "PIE",
        "data_path": "datasets/PIE",
        "classnum": 68,
        "dims": [1024, 1024, 1024],
        "train_bs": 200,
        "test_bs": 325,
    }
}

DEFAULT_DATASET = "Caltech101-20"

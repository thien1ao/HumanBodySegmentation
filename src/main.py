from .build_dataset import build_train_test
from .utility import save

def main():
    train, test = build_train_test()
    save(train, test)


if __name__ == "__main__":
    main()
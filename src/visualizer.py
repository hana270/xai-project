import matplotlib.pyplot as plt

def plot_accuracy(models):
    names = []
    accs = []

    for name, (_, acc) in models.items():
        names.append(name)
        accs.append(acc)

    plt.bar(names, accs)
    plt.title("Model Accuracy Comparison")
    plt.savefig("accuracy.png")
    plt.close()
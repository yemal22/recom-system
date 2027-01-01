import matplotlib.pyplot as plt
from pathlib import Path

folder = Path(__file__).resolve().parents[1] / 'figures'
folder.mkdir(exist_ok=True)
ink, grey, paper = '#0d0d0d', '#6b6b6b', '#f2f2f2'
plt.rcParams.update({
    'figure.figsize': (6.2, 3.2), 'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'font.size': 9, 'text.color': ink, 'axes.labelcolor': ink, 'axes.edgecolor': '#cccccc',
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False,
    'axes.titlelocation': 'left', 'axes.titleweight': 'bold', 'axes.titlepad': 12,
    'xtick.color': grey, 'ytick.color': grey, 'xtick.major.size': 0, 'ytick.major.size': 0,
    'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': '#e7e7e7',
    'axes.axisbelow': True, 'legend.frameon': False, 'pdf.fonttype': 42
})


def save(name):
    plt.tight_layout()
    plt.savefig(folder / (name + '.pdf'), bbox_inches='tight')
    plt.show()

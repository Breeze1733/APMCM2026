"""In-process compatibility probe for the archived HGB's midpoint quantile bins."""
import numpy as np
from sklearn.ensemble._hist_gradient_boosting import binning


def midpoint_bins(data,max_bins,sample_weight=None):
    finite = np.sort(data[~np.isnan(data)])
    values = np.unique(finite)
    if len(values) <= max_bins:
        edges = (values[:-1] + values[1:]) * .5
    else:
        edges = np.percentile(finite,np.linspace(0,100,max_bins+1)[1:-1],method="midpoint")
    return np.minimum(edges,binning.ALMOST_INF)


def enable():
    binning._find_binning_thresholds = midpoint_bins

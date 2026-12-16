from scipy.optimize import curve_fit
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

def gaussian(x, mu, sigma):
    return (1/(np.sqrt(2*np.pi)*sigma))*np.exp(-np.power(x-mu, 2)/(2*np.power(sigma, 2)))

def fit_gaussian(data_list, bins):
    """
    Fits a Gaussian to non-Gaussian data. The fit is performed on three parameters in (A/(sqrt(2pi)sigma))*Exp(-(x-mu)^2/2sigma^2).
    
    Parameters:
        data_list: NumPy array of data to be binned and fitted to.
        bins: How many (evenly-spaced) bins to use in constructing the histogram.
        
    Assumptions:
        - the Gaussian is centred near or at the peak.
        - the Gaussian is most of the distribtuion, aka the distribution is approximately Gaussian.
        - the Gaussian part contains at least 5 points (the centre plus two on each side). [If you find this condition is not true, increase bins]
    
    Returns:
        - float: The best fit to mu (mean)
        - float: The best fit to sigma (standard deviation)
        - float: The best fit reduced chi squared
        - Numpy array: The covariance matrix for the fit [best fit parameter estimates are given by np.sqrt(np.diag(covariance))]
    """
    
    #Compute standard deviation
    sample_std_dev = np.sqrt(np.sum(np.power(data_list - np.mean(data_list), 2))/(len(data_list)-1))
 
    #Divide into bins and normalise
    counts, bins = np.histogram(data_list, bins=bins)
    bin_width = bins[1] - bins[0]
    counts = counts/np.sum(counts*bin_width)
    
    #Compute centrepoints of bins
    means = np.array([np.average([bins[i], bins[i+1]]) for i in range(len(bins)-1)])
    
    #Find index of the peak
    peak_index = 0
    for i in range(len(counts)):
        if counts[i] > counts[peak_index]:
            peak_index = i
    
    peak_position = bins[peak_index] + bin_width/2
    
    #Setup for looping to find best fit
    best_params = [0, 0]
    cov = []
    best_reduced_chi_squared = 100000000000000000000000000000
    best_j = 3
    
    #Loop over points, adding one on each side of the peak until an edge is reached
    for j in range(3, 2*min(peak_index, len(counts) - peak_index - 1)+2, 2):
        
        #Choose the j points closest to the peak, including peak.

        k = int((j-1)/2)
        fit_counts = np.array(counts[peak_index-k:peak_index+k+1])
        fit_means = np.array(means[peak_index-k:peak_index+k+1])
        
        #Compute the curve fit
        
        try:
            popt, pcov = curve_fit(gaussian, fit_means, fit_counts, p0=[means[peak_index], sample_std_dev])
        except:
            continue
        
        #plt.scatter(fit_means, fit_counts)

        #plt.scatter(means, [gaussian(means[i], popt[0], popt[1], popt[2]) for i in range(len(means))])

       
        #Compute the predicted counts in each bin
        predictions = len(data_list) * (norm.cdf(fit_means + bin_width/2, loc=popt[0], scale=popt[1]) - norm.cdf(fit_means - bin_width/2, loc=popt[0], scale=popt[1]))
        
        #Compute reduced chi squared
        observed_counts = fit_counts*len(data_list)*bin_width #Undoing densities
        reduced_chi_squared = np.sum(np.power((observed_counts - predictions), 2) / (predictions)) / (len(fit_counts) - 2)

        #Update maximum of chi squared if this is better and peak is within 2 bins of the actual peak, otherwise continue
        if (abs(reduced_chi_squared - 1) < abs(best_reduced_chi_squared - 1)) and (abs(popt[0] - peak_position) < 2*bin_width):
            best_params = popt
            cov = pcov
            best_reduced_chi_squared = reduced_chi_squared
            best_j = j
    
    
    
    #Try adding one-sided tails
    k = int((best_j-1)/2)
    for j in range(peak_index - k):
            fit_counts = np.array(counts[peak_index-k-j:peak_index+k+1])
            fit_means = np.array(means[peak_index-k-j:peak_index+k+1])
                
            #Compute the curve fit
            
            try:
                popt, pcov = curve_fit(gaussian, fit_means, fit_counts, p0=[means[peak_index], sample_std_dev])
            except:
                continue
            
            #Compute the predicted counts in each bin
            predictions = len(data_list) * (norm.cdf(fit_means + bin_width/2, loc=popt[0], scale=popt[1]) - norm.cdf(fit_means - bin_width/2, loc=popt[0], scale=popt[1]))
            
            #Compute reduced chi squared
            observed_counts = fit_counts*len(data_list)*bin_width #Undoing densities
            reduced_chi_squared = np.sum(np.power((observed_counts - predictions), 2) / (predictions)) / (len(fit_counts) - 2)
            
            #Update maximum of chi squared if this is better, otherwise continue

            if (abs(reduced_chi_squared - 1) < abs(best_reduced_chi_squared - 1)) and (abs(popt[0] - peak_position) < 2*bin_width):
                best_params = popt
                cov = pcov
                best_reduced_chi_squared = reduced_chi_squared

    for j in range(len(counts) - peak_index - k):
            fit_counts = np.array(counts[peak_index-k:peak_index+k+1+j])
            fit_means = np.array(means[peak_index-k:peak_index+k+1+j])
                
            #Compute the curve fit
            
            try:
                popt, pcov = curve_fit(gaussian, fit_means, fit_counts, p0=[means[peak_index], sample_std_dev])
            except:
                continue
            
            #plt.scatter(fit_means, fit_counts)
    
            #plt.scatter(means, [gaussian(means[i], popt[0], popt[1], popt[2]) for i in range(len(means))])
            
            #Compute the predicted counts in each bin
            predictions = len(data_list) * (norm.cdf(fit_means + bin_width/2, loc=popt[0], scale=popt[1]) - norm.cdf(fit_means - bin_width/2, loc=popt[0], scale=popt[1]))
            
            #Compute reduced chi squared
            observed_counts = fit_counts*len(data_list)*bin_width #Undoing densities
            reduced_chi_squared = np.sum(np.power((observed_counts - predictions), 2) / (predictions)) / (len(fit_counts) - 2)
            
            #Update maximum of chi squared if this is better, otherwise continue
    
            if (abs(reduced_chi_squared - 1) < abs(best_reduced_chi_squared - 1)) and (abs(popt[0] - peak_position) < 2*bin_width):
                best_params = popt
                cov = pcov
                best_reduced_chi_squared = reduced_chi_squared
        
    mu, sigma = best_params

    """
    #Optional Plotting
    plt.scatter(means, counts)
    plt.scatter(means, [gaussian(means[i], mu, sigma) for i in range(len(means))])
    """
    
    return [mu, sigma, best_reduced_chi_squared, cov]
        
if __name__ == '__main__':
    print(fit_gaussian(np.random.normal(5, 1, 50000), 50))

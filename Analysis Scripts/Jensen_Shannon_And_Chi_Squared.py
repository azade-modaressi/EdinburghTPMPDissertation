import json
import numpy as np
from gaussian_fitter import fit_gaussian
from gaussian_fitter import gaussian
import matplotlib.pyplot as plt
from scipy.stats import norm

"""
Measures of departure from the Gaussian as a function of scale factor. The measures are relative to the pure sample variance and the variance of a best-fit Gaussian..

Chi-squared is the sample-weighted chi-squared deviation of the fitted variances from the sample variances
JSD is the Jenson-Shannon Distance as measured between the fitted Gaussian and the distribution of deltas, treated as probability distributions.

Goodness of fit is plotted as a diagnostic measure.

There are a number of if-else and try-except statements that exist to handle missing R=30 data
"""
#Parameters from the full dataset

index_list = [str(i) for i in range(102) if i not in (79, 80)]
radius_list = ["10", "20", "30", "40"]

#Compute the Kullback-Leibler Divergence between two PDs

def KLD(P, Q):
    #P and Q must be np arrays.

    #We assume P and Q are discrete probability distributions as functions of a shared x, which are scale factors for our purposes.

    mask = P > 0 #for trimming P=0 which sets to 0 by definition (despite being -inf or nan depending on interpretation)

    return np.sum(P[mask] * np.log(P[mask] / Q[mask])) #log is base e here



#Compute the Jensen Shannon Distances at each scale factor for our dataset

def JSD(dataset):
    
    #Set up for storing calculated JSD for each index, ordered by radius

    JSDs = [[],[],[],[]]
    
    counter = 0
    
    for point in dataset:
        
        if point != []:
        
            #Define P to be the probability distribution of the sample, trimmed to exclude outliers

            P, edges = np.histogram(point[1], bins=25, density=False)
            P = P/np.sum(P) #Normalise to make a prob dist

            
            #Define Q to be the probability of falling in a bin according to the fit Gaussian

            Q = []
            mu, sigma = point[3]
            Gaussian = norm(loc=mu, scale=sigma)
            
            for i in range(len(edges)-1):
                Q.append(Gaussian.cdf(edges[i+1]) - Gaussian.cdf(edges[i]))
            
            Q = np.array(Q)
            
            #Define the mixture distribution

            M = 0.5*(P+Q)
            
            #Calculate the JSD of P and Q

            jensen_shannon = np.sqrt(0.5*KLD(P, M) + 0.5*KLD(Q, M))
    
            JSDs[counter].append(jensen_shannon)
        
        else:
            JSDs[counter].append(np.nan)
            
        #Move to the next radius, looping back to R=10

        counter = counter + 1
        if counter == 4:
            counter = 0
            
    return JSDs

#Compute the chi squared deviation between the standard deviations

def chiSquared(dataset):
    
    #Set up data storage

    chiSquareds = []
    
    #For each index in the dataset, compute the weighted chi squared across radii using the sample as the prior and testing for departure of fit from observation

    for i in range(0, len(dataset), 4):
        sample_sigmas = np.array([point[2] for point in dataset[i:i+4] if point != []])
        fit_sigmas = np.array([point[3][1] for point in dataset[i:i+4] if point != []])
        chi_squared = np.sum(np.power((fit_sigmas - sample_sigmas) / sample_sigmas, 2))
        chiSquareds.append(chi_squared/len(fit_sigmas))

    return chiSquareds

#Organise the reduced chi squareds from the fits

def reducedChiSquared(dataset):
    
    #Set up data storage

    redChiSquareds = [[],[],[],[]]
    
    #For each point, record the reduced chi squared according to the radius

    count = 0
    for point in dataset:
        if point != []:
            redChiSquareds[count].append(point[4])
        else:
            redChiSquareds[count].append(np.nan)
        
        #Increment the radius counter, resetting back to 10 Mpc

        count = count + 1
        if count == 4:
            count = 0
        
    return redChiSquareds
    
def main():

    #For holding onto data in the format [[deltas], [trimmed_deltas], sample_variance, [fit params], fit_reduced_chi^2, radius, index, redshift, scale]

    data = []
    
    #Iterate over indexes and radii to find all available data

    for i in index_list:
        for r in radius_list:
            try:
                #Load the file corresponding to i and r

                with open("./data/unfixedCentres_Index_"+str(i)+"_R_"+str(r)+"/unfixedCentres_Index_"+str(i)+"_R_"+str(r)+".json", 'r') as f:
                    file_in=json.load(f)
                    
                    #Load deltas and convert to array

                    deltas=file_in['deltas'][0]
                    deltas=np.array(deltas)
    
                    #Load redshifts and convert to scale

                    redshift=file_in['redshift']
                    a=np.power((1+redshift),-1)
    
                    #Load radius

                    radius=file_in['radius'].split()[0]
                    
                    #Compute sample variance

                    variance = np.sum(np.power(deltas - np.average(deltas), 2))/(len(deltas) - 1)
                    
                    #Trim outliers (for histogram binning consistency)

                    sample_sigma=np.sqrt(variance)
                    five_sigma_above_mean = 5*sample_sigma + np.mean(deltas)
                    gaussian_points=[]
                    for delta in deltas:
                        if float(delta) <= float(five_sigma_above_mean):
                            gaussian_points.append(float(delta))
                        else:
                            continue
                    gaussian_points = np.array(gaussian_points)
                    
                    #Fit a Gaussian to the core

                    fit=fit_gaussian(gaussian_points, 25)
                    mu, fit_sigma, red_chi_squared, cov = fit
                    
                    #A failed fit will return sigma = 0

                    if fit_sigma == 0:
                        print("Fit corresponding to i=" + str(i) + " and r=" + str(r) + " failed! Excluding it from the graph.")
                        data.append([])
                        continue
                    
                    #Save the data to the list for processing

                    data.append([deltas, gaussian_points, sample_sigma, [mu, fit_sigma], red_chi_squared, str(int(float(radius))), i, redshift, a])
            
            except:
                data.append([])

            
    #The data is now ready to be used to make plots. We begin by computing the values to graph and extracting x info.

    x = [] #the scale factors from each data point, in order

    unique_x = [] #For keeping track of the unique values, in order

    for d in data:
        if d != []:
            x.append(float(d[-1]))
            if float(d[-1]) not in unique_x:
                unique_x.append(float(d[-1]))
        else:
            x.append(1000) #This will never appear in a scatter plot

            
    xs = [[],[],[],[]] #The scale factors divided into radii

    for i in range(0, len(x), 4):
        xs[0].append(x[i])
        xs[1].append(x[i+1])
        xs[2].append(x[i+2])
        xs[3].append(x[i+3])
        
    jsd = JSD(data) #Jensen-Shannon Distances by radius in scale order

    RCS = reducedChiSquared(data) #reduced chi squareds by radius in scale order

    CS = chiSquared(data) #chi squared deviations in scale order

    
    #Set up plotting window

    left = 0.2
    width = 0.6
    
    #Place the actual plotting grids

    fig = plt.figure(figsize=(10, 10))
    
    #fmt [left, bottom, width, height]

    ax1 = plt.axes([left, 1, width/2, 0.3])
    ax2 = plt.axes([left+width/2, 1, width/2, 0.3], sharey=ax1)
    ax3 = plt.axes([left, 0.7, width/2, 0.3], sharex=ax1, sharey=ax1)
    ax4 = plt.axes([left+width/2, 0.7, width/2, 0.3], sharex=ax2, sharey=ax1)
    ax6 = plt.axes([left, 0, width, 0.3])
    ax5 = plt.axes([left, 0.3, width, 0.3], sharex=ax6)
    
    #Ticks at the bottom of the top plots

    ax3.xaxis.tick_bottom()
    ax4.xaxis.tick_bottom()
    
    #Adjust ticks for square plots

    ax1.xaxis.set_visible(False)
    ax2.xaxis.set_visible(False)
    ax2.yaxis.set_visible(False)
    ax4.yaxis.set_visible(False)
    ax1.set_yticks(np.arange(0.05, 0.4, 0.05))
    ax1.set_ylim(0, 0.4)
    ax3.set_xticks(np.arange(0.2, 1, 0.2))
    ax4.set_xticks(np.arange(0.2, 1, 0.2))
    
    #Set x ticks on bottom of plot 6 and clear from 5, then set y ticks

    ax5.xaxis.set_visible(False)
    ax6.set_xticks(np.arange(0, 1.1, 0.2))
    ax5.set_yticks(np.arange(0, 0.09, 0.01))
    ax6.set_yticks(np.arange(0, 3.5, 0.5))
    
    #Plot the data
    
    colours = plt.get_cmap('cool')(np.linspace(0, 1, 5))
    colours[:, :3] *= 0.8

    ax5.scatter(unique_x, CS, color=colours[3]) #There is a CS for every value, whether or not an R=X failed for any X.

    ax1.scatter(xs[0], jsd[0], label='Radius ' + radius_list[0] + " Mpc", color=colours[0])
    ax2.scatter(xs[1], jsd[1], label='Radius ' + radius_list[1] + " Mpc", color=colours[1])
    ax3.scatter(xs[2], jsd[2], label='Radius ' + radius_list[2] + " Mpc", color=colours[2])
    ax4.scatter(xs[3], jsd[3], label='Radius ' + radius_list[3] + " Mpc", color=colours[4])
    ax6.scatter(xs[0], RCS[0], label='Radius ' + radius_list[0] + " Mpc", color=colours[0])
    ax6.scatter(xs[1], RCS[1], label='Radius ' + radius_list[1] + " Mpc", color=colours[1])
    ax6.scatter(xs[2], RCS[2], label='Radius ' + radius_list[2] + " Mpc", color=colours[2])
    ax6.scatter(xs[3], RCS[3], label='Radius ' + radius_list[3] + " Mpc", color=colours[4])
    
    #Set the axes and legends

    ax1.set_xlim(0, 1)
    ax2.set_xlim(0, 1)
    ax3.set_xlim(0, 1)
    ax4.set_xlim(0, 1)
    ax5.set_xlim(0, 1)
    ax6.set_xlim(0, 1)
    ax6.set_ylim(0, 3.5)
    ax1.legend()
    ax2.legend()
    ax3.legend()
    ax4.legend()
    ax6.legend()
    
    #Place labels

    #Shared y-axis label

    fig.text(left - 0.07, 1.0, "Jensen–Shannon Distance", rotation=90, va='center', ha='center')
    
    #Shared x-axis label

    fig.text(left + width/2, 0.65, "Scale Factor ($a$)", va='center', ha='center')
    
    #Middle plot y-axis label

    fig.text(left - 0.07, 0.45, r"Mean Squared Fractional Deviation in $\sigma$", rotation=90, va='center', ha='center')
    
    #Bottom plot y-axis label

    fig.text(left - 0.07, 0.15, r"Reduced $\chi^2$ (Gaussian g.o.f.)", rotation=90, va='center', ha='center')
    
    #Bottom plot x-axis label

    fig.text(left + width/2, -0.05, r"Scale Factor ($a$)", va='center', ha='center')

    fig.savefig("MeasuresOfNonGaussianBehaviour.pdf", dpi=300, bbox_inches='tight', pad_inches=0.1)

if __name__ == '__main__':
    main()

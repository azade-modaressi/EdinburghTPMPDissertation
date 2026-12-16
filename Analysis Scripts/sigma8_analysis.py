import json
import numpy as np
import matplotlib.pyplot as plt
import scipy.integrate as I
from matplotlib.colors import PowerNorm
from matplotlib.ticker import MultipleLocator
from matplotlib.colors import LinearSegmentedColormap

#Parameters from the full dataset
index_list = [str(i) for i in range(102)]
radius_list = [str(i) for i in range(10, 50, 3)]

#Simulation constants
Omega_M = 0.285
Omega_L = 1 - Omega_M
h = 0.695
L = 100.0

#Transfer function for BBKS power spectrum
def transfer(k):
    
    #The transfer function is usually defined in terms of a unitless k as here
    q = k / (Omega_M * h)

    #Handle divergent case
    if q == 0:
        return 1.0

    return (np.log1p(2.34*q) / (2.34*q) * (1 + 3.89*q + (16.1*q)**2 + (5.46*q)**3 + (6.71*q)**4)**(-0.25))

#Integrand for the BBKS power spectrum integral
def integrand(k, R, n):
    
    #Convenience variable
    x = R*k

    return (9 * k**(n+2) / x**6 * (np.sin(x) - x*np.cos(x))**2 * transfer(k)**2)

#Compute the variance expected for BBKS spectrum, excluding linear growth factor
def computeVar(R, n, A, lower_bound):
    integral, error = I.quad(integrand, lower_bound, np.inf, args=(R, n), limit=1000, epsabs=1e-10, epsrel=1e-6)

    return A * integral / (2*np.pi**2)

#Generate discrete Fourier modes for a periodic cubic box
def generateModes(L, nmax=32):

    #Permitted integer components of the wavevector
    m = np.arange(-nmax, nmax+1)

    nx, ny, nz = np.meshgrid(m, m, m, indexing="ij", sparse=True)

    #Squared magnitude of each integer wavevector
    n_squared = nx**2 + ny**2 + nz**2

    #Exclude the zero mode and impose an upper cutoff
    n_squared = n_squared[(n_squared > 0)]

    #Determine unique magnitudes and their multiplicities
    n_squared, multiplicities = np.unique(n_squared, return_counts=True)

    #Convert to physical comoving wavenumbers
    k = (2*np.pi/L)*np.sqrt(n_squared)

    return k, multiplicities


#Summand for the BBKS power spectrum discrete sum
def summand(k, R, n):

    #Convenience variable
    x = R*k

    return (9 * k**n / x**6 * (np.sin(x) - x*np.cos(x))**2 * transfer(k)**2)


#Compute discrete variance, excluding linear growth factor
def computeVarDiscrete(R, n, A, L, modes):

    k, multiplicities = modes

    #Evaluate summand for each unique wavenumber
    terms = np.array([summand(ki, R, n) for ki in k])

    return A * np.sum(multiplicities * terms) / L**3 #multiplicities provide a small time save from repeated computations

#Terms in the computation of the discrete variance, excluding linear growth factor, for use in viewing contributions from each term
def computeVarTermsDiscrete(R, n, A, L, modes):

    k, multiplicities = modes

    #Evaluate summand for each unique wavenumber
    terms = np.array([summand(ki, R, n) for ki in k])

    return A * terms * multiplicities / L**3

#Compute the percentage contribution of each Fourier shell
def computeShellFractions(R, n, A, L, modes):

    terms = computeVarTermsDiscrete(R, n, A, L, modes)

    return 100 * terms / np.sum(terms)

#Convenience function for linear growth function
def E(a):
    return np.sqrt(Omega_M/a**3 + Omega_L)

#Compute unnormalised linear growth function from Heath 1977 for LCDM
def growth(a):
    
    #Here, x is functionally a dummy variable; in the text, it is labelled as a'
    integral, error = I.quad(lambda x: 1/(x**3 * E(x)**3), 0, a, epsabs=1e-12, epsrel=1e-9)

    return 2.5 * Omega_M * E(a) * integral

#Compute the normalised linear growth factor
def growthFactor(z):
    
    #Change variable to scale
    a = 1/(1+z)
    
    #Return normalised growth
    return growth(a)/growth(1.0)

#Plot a 2x2 grid of predictions with a sampling of 4 indices
#The chosen indices are 0, 65, 87, 101 corresponding to scales 0.01, 0.3368, 0.6615, 1
def plotPredictions(sample, cont, adj, disc, radii):
    
    #Set up plotting window
    fig, axs = plt.subplots(2, 2, sharex=True, sharey=False, layout='constrained')
    fig.supxlabel('Radius (Comoving Mpc/h)')
    fig.supylabel('Percent Deviation from Observations')
    
    #Choose 4 indices to plot on
    inds = [0, 65, 87, 101]
    scales = [0.01, 0.3368, 0.6615, 1]
    
    #Plot colours
    colours = plt.get_cmap('plasma')(np.linspace(0, 0.75, 3))
    
    for i in range(len(inds)):
        j = inds[i]
        scale = scales[i]
        jradii = np.array(radii[j])
        jsample = np.array(sample[j])
        jcont = np.array(cont[j])
        jadj = np.array(adj[j])
        jdisc = np.array(disc[j])
        
        percdiff_cont = 100*(jcont-jsample)/jsample
        percdiff_adj = 100*(jadj-jsample)/jsample
        percdiff_disc = 100*(jdisc-jsample)/jsample
        
        axs[i//2][i%2].scatter(jradii, percdiff_cont, label='Infinite-Volume Continuous Variance', color=colours[0])
        axs[i//2][i%2].scatter(jradii, percdiff_adj, label='Finite-Volume Continuous Variance', color=colours[1])
        axs[i//2][i%2].scatter(jradii, percdiff_disc, label='Discrete Variance', color=[colours[2]])
        axs[i//2][i%2].hlines(0, 4, 49, colors='black', linestyles='dashed')
        
        axs[i//2][i%2].set_title(r'$a = $ ' + str(scale), fontsize=10)
        axs[i//2][i%2].grid(True)
          
    #Set up legend
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
    
    #Save the figure
    fig.savefig('PredictionComparison.pdf', bbox_inches='tight')
    
#Plot the first five terms corresponding to the discrete prediction
def plotShells(radii, n, A, L, modes):
    
    #Set up plotting window
    fig, axs = plt.subplots(1, sharex=True, sharey=False, figsize=(6, 6), layout='constrained')
    fig.supxlabel('Radius (Comoving Mpc/h)')
    fig.supylabel(r'The Quantity $f_s(R)$, Expressed as a Percent')
    axs.yaxis.set_minor_locator(MultipleLocator(5))
    axs.set_ylim(0, 100)
    axs.grid(True)
    
    #Set valid colours
    colours = plt.cm.viridis(np.linspace(0, 0.8, 7))
    
    j = 101 #Since this is independent of z, we might as well just pick one
    jradii = np.array(radii[j])
        
    terms_by_radius = [computeShellFractions(R, n, A, L, modes) for R in jradii]
        
    for k in range(7):
        terms = [terms_by_radius[l][k] for l in range(len(jradii))]
        
        #The seventh shell is s=8 as s=7 does not exist
        if k != 6:
            label='s='+str(k+1)
        else:
            label='s='+str(k+2)
            
        axs.scatter(jradii, terms, label=label, color=colours[k])
    
    #Set up legend
    handles, labels = axs.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.15), ncol=4, frameon=False)
    
    #Save the figure
    fig.savefig('FirstSevenShells.pdf', bbox_inches='tight')

#Plot the ratio predicted/observed for the inf-vol cont and discrete methods
def ratioPlots(sample, cont, disc, radii):
    
    #Set up plotting window
    fig, axs = plt.subplots(4, 2, sharex=True, sharey=False, figsize=(12, 6), layout='constrained')
    fig.supxlabel('Radius (Comoving Mpc/h)')
    fig.supylabel('Ratio of Variances Observed/Predicted')
    
    #Choose 4 indices to plot on
    inds = [0, 65, 87, 101]
    scales = [0.01, 0.3368, 0.6615, 1]
    
    #Set valid colours
    colours = plt.cm.plasma(np.linspace(0, 0.8, 8))
    
    #Plot each of the four indices
    for i in range(len(inds)):
        
        #Load data
        j = inds[i]
        scale = scales[i]
        jradii = np.array(radii[j])
        jsample = np.array(sample[j])
        jcont = np.array(cont[j])
        jdisc = np.array(disc[j])
        
        #Compute corrections and plot them
        ratio_cont = jsample/jcont
        ratio_disc = jsample/jdisc
        
        axs[i][0].scatter(jradii, ratio_cont, label='Infinite-Volume Continuous Variance', color=colours[2*i])
        axs[i][1].scatter(jradii, ratio_disc, label='Discrete Variance', color=colours[2*i+1])
        
        #Add marking lines
        axs[i][0].hlines(1, 4, 49, colors='black', linestyles='dashed')
        axs[i][1].hlines(1, 4, 49, colors='black', linestyles='dashed')
        axs[i][0].vlines(8, 0, 2, colors='black', linestyles='dashed')
        axs[i][1].vlines(8, 0, 2, colors='black', linestyles='dashed')
        
        #Set well-fitted y ranges
        axs[i][0].set_ylim(min(ratio_cont) - 0.05, max(ratio_cont) + 0.05)
        axs[i][1].set_ylim(min(ratio_disc) - 0.05, max(ratio_disc) + 0.05)
        
        #Add minor ticks
        axs[i][0].xaxis.set_minor_locator(MultipleLocator(2))
        axs[i][1].xaxis.set_minor_locator(MultipleLocator(2))
        
        #Set the index labels
        axs[i][1].yaxis.set_label_position('right')
        axs[i][1].set_ylabel(r'$a = $ ' + str(scale))
        
        #Add grids
        axs[i][0].grid(True)
        axs[i][1].grid(True)
        
        
    #Set the column labels
    axs[0][0].xaxis.tick_bottom()
    axs[0][1].xaxis.tick_bottom()
    axs[0][0].xaxis.set_label_position('top')
    axs[0][1].xaxis.set_label_position('top')
    axs[0][0].set_xlabel("Infinite-Volume Continuous")
    axs[0][1].set_xlabel("Discrete")
          
    #Save the figure
    fig.savefig('SquigglyRatios.pdf', bbox_inches='tight')

#A Gram matrix is functionally a correlation matrix (i.e. Pearson) but is not centred by means. 
#It is also equivalent to looking at inner norms in function spaces for our purposes
def gramMatrix(j, radii, disc, n, A, L, modes):
    
    #Fetch the relevant radii
    jradii = np.array(radii[j])
    
    #Precompute all shell fractions once
    terms_by_radius = np.array([computeShellFractions(R, n, A, L, modes)for R in jradii])
    
    N = 7 #How many shells
    
    #Get that many shells worth of data from the fractions
    X = terms_by_radius[:, :N]

    #Normalise
    X_norm = X / np.linalg.norm(X, axis=0)
    
    #This is effectively a dot product of normalised vectors
    overlap = X_norm.T @ X_norm
    
    #Set up plotting
    fig, ax = plt.subplots(1, figsize=(9, 6))
    
    #Label the axes, note that B_7 does not exist as s=7 impossible
    labels = [fr'$B_{{{i+1}}}$' for i in [0, 1, 2, 3, 4, 5, 7]]
    
    ax.set_xticks(np.arange(N), labels=labels)
    ax.set_yticks(np.arange(N), labels=labels)
    
    #Annotate each square
    for i in range(N):
        for j in range(N):
            continue
            ax.text(j, i, f'{overlap[i, j]:.2f}', ha='center', va='center', color='white' if abs(overlap[i, j]) > 0.6 else 'black')

    im = ax.imshow(overlap, cmap='Blues', vmin=0, vmax=1)
    
    fig.colorbar(im, ax=ax, label='Correlation coefficient')
    
    #Save the figure
    fig.savefig('GramMatrix.pdf', bbox_inches='tight')
    
#This method was exploratory and is not used in the final dissertation
#Fit the terms B_n for the first four shells in the theoretical correction term equation
def fitBiasTerms(j, radii, sample, disc, n, A, L, modes):
    
    #Load the radii and compute the correction term
    jradii = np.array(radii[j])
    jsample = np.array(sample[j])
    jdisc = np.array(disc[j])

    y_data = jsample / jdisc

    #Precompute all shell fractions once
    terms_by_radius = np.array([computeShellFractions(R, n, A, L, modes)for R in jradii])

    #Select the shells to fit
    shells = [0, 1, 2, 3, 4, 5, 6]
    X = terms_by_radius[:, shells]

    #Perform linear least-squares fit
    B, residuals, rank, singular_values = np.linalg.lstsq(X, y_data - 1, rcond=None)

    #Evaluate fitted function
    y_fit = 1 + X @ B

    #Degrees of freedom
    N, p = X.shape
    dof = N - p

    #Estimate residual variance
    sigma_squared = np.sum((y_data - y_fit)**2) / dof
    
    #Calculate covariance matrix
    pcov = sigma_squared * np.linalg.inv(X.T @ X)
    
    #Calculate parameter uncertainties
    perr = np.sqrt(np.diag(pcov))
    
    #Technically we have fitted for B_n-1, so we correct that now
    B = B + 1
    
    # Print fitting statistics
    print("Parameters:", B)
    print("Parameter errors:", perr)
    print("Parameter errors (%):", 100*perr/np.abs(B))

    # Plot original data and fitted function
    fig, ax = plt.subplots()

    ax.scatter(jradii, y_data, label='Data')
    ax.scatter(jradii, y_fit, label=f'Fitted to {p} shells')

    ax.legend()
    
#Plot heatmaps of C(R) for every index
def heatmaps(radii, sample, disc, cont):
    
    #Plot colours
    cmap = LinearSegmentedColormap.from_list(
    "PrussianImperial",
    [
        (0.00, "#FFFFFF"),
        (0.05, "#CFDFE4"),
        (0.12, "#83B9C4"),
        (0.22, "#438DAA"),
        (0.35, "#205C89"),
        (0.50, "#303F85"),
        (0.70, "#4D2878"),
        (1.00, "#350C49"),
    ],
    N=256
    )
    
    #Flatten the data across all indices
    R = np.concatenate(radii)
    S = np.concatenate(sample)
    D = np.concatenate(disc)
    C = np.concatenate(cont)
    
    #Compute the observed / predicted ratios
    ratio_cont = S / C
    ratio_disc = S / D
    
    #Define radial bin edges using midpoints
    unique_R = np.unique(R)
    midpoints = (unique_R[:-1] + unique_R[1:]) / 2
    
    x_bins = np.concatenate([[unique_R[0] - (unique_R[1] - unique_R[0]) / 2], midpoints, [unique_R[-1] + (unique_R[-1] - unique_R[-2]) / 2]])
    
    #Prepare multipanel figure
    fig, axs = plt.subplots(2, 1, figsize=(7, 12),sharex=True, sharey=False, layout='constrained')
    
    fig.supxlabel('Radius (Comoving Mpc/h)')
    fig.supylabel('Ratio of Variances Observed / Predicted')
    
    #Shared colour normalisation
    norm = PowerNorm(gamma=0.7, vmin=0, vmax=1)
    
    #Plot both heatmaps
    for ax, ratio, title in zip(axs, [ratio_cont, ratio_disc], ['Continuous Prediction', 'Discrete Prediction']):
    
        #Define ratio bins
        y_bins = np.linspace(min(ratio.min(), 1), max(ratio.max(), 1), 21)
        
        #Calculate the unnormalised histogram
        H, xedges, yedges = np.histogram2d(R, ratio,bins=[x_bins, y_bins],density=False)
    
        #Normalise independently at each radius
        totals = H.sum(axis=1, keepdims=True)
    
        H = np.divide(H, totals)
    
        #Plot conditional probability
        h = ax.pcolormesh(xedges, yedges, H.T, cmap=cmap, shading='flat',norm=norm)
    
        #Reference lines for agreement
        ax.axhline(1, color="black", linestyle="--", alpha=0.8)
        ax.axvline(8, color="black", linestyle="--", alpha=0.8)
    
        ax.set_title(title)
        ax.set_box_aspect(1)
        ax.xaxis.set_minor_locator(MultipleLocator(2))
      
    #Investigate the radius 8 measurements specifically
    correction_cont_8 = ratio_cont[R == 8]
    correction_disc_8 = ratio_disc[R == 8]
    
    #Means
    cont_8_av = np.mean(correction_cont_8)
    disc_8_av = np.mean(correction_disc_8)
    
    #Variances
    variance_cont_8 = np.var(correction_cont_8, ddof=1)
    variance_disc_8 = np.var(correction_disc_8, ddof=1)
    
    #Standard errors
    cont_8_stderr = np.sqrt(variance_cont_8 / len(correction_cont_8))
    disc_8_stderr = np.sqrt(variance_disc_8 / len(correction_disc_8))
    
    #Print as diagnostic info
    print("The continuous correction is " + str(cont_8_av) + " pm " + str(cont_8_stderr) + " (standard error) for var(8)")
    print("The discrete correction is " + str(disc_8_av) + " pm " + str(disc_8_stderr) + " (standard error) for var(8)")

    #Shared colourbar
    fig.colorbar(h, ax=axs, location='right', label=r'Conditional probability $P(\mathrm{ratio\ bin}\mid R)$')
    
    #Save figure
    fig.savefig('Correction_Over_Radius_HeatMaps.pdf', bbox_inches='tight')

def firstTenIndicesCorrections(radii, sample, disc, cont, scales):
    
    #Plot colours
    colours = [
    '#D4B9E5',  # 0 - Lilac
    '#B58ACB',  # 1 - Lavender
    '#9261B0',  # 2 - Amethyst
    '#713A91',  # 3 - Royal purple
    '#4D1B69',  # 4 - Aubergine

    '#9C6808',  # 5 - Dark golden yellow
    '#BC870D',  # 6 - Deep gold
    '#D5A21E',  # 7 - Golden yellow
    '#E7BA43',  # 8 - Rich honey
    '#F1D078',  # 9 - Light honey
    ]
    
    #First 10 redshifts
    redshifts = [99.0, 19.90800041278718, 19.351374681736875, 18.809567785503386, 18.109529749704407,
 0.11428701674799546, 0.08454556497985721, 0.0555979427547193, 0.020497513061347394, 0.0]
    
    #Prepare multipanel figure
    fig, axs = plt.subplots(2, 1, figsize=(7, 12),sharex=True, sharey=False, layout='constrained')
    
    fig.supxlabel('Radius (Comoving Mpc/h)')
    fig.supylabel('Ratio of Variances Observed / Predicted')
    
    for i in range(len(axs)):
        
        ax = axs[i]
        title = ["Continuous Prediction", "Discrete Prediction"][i]
        ax.set_title(title)
        
        for j in range(0, 5):
            
            #Convert to arrays
            radiis = np.array(radii[j])
            samples = np.array(sample[j])
            discs = np.array(disc[j])
            conts = np.array(cont[j])
            
            #Compute the observed / predicted ratios
            ratio_cont = samples / conts
            ratio_disc = samples / discs
            
            ratios = [ratio_cont, ratio_disc][i]
            
            ax.scatter(radiis, ratios, color=colours[j], label = round(redshifts[j], 3))
            
        for j in range(0, 5):
            
            #Convert to arrays
            radiis = np.array(radii[-j-1])
            samples = np.array(sample[-j-1])
            discs = np.array(disc[-j-1])
            conts = np.array(cont[-j-1])
            
            #Compute the observed / predicted ratios
            ratio_cont = samples / conts
            ratio_disc = samples / discs
            
            ratios = [ratio_cont, ratio_disc][i]
            
            ax.scatter(radiis, ratios, color=colours[-j-1], label = round(redshifts[-j-1], 3))
            
    #Set up legend
    handles, labels = axs[0].get_legend_handles_labels()
    order = [0, 9, 1, 8, 2, 7, 3, 6, 4, 5]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc='lower center', bbox_to_anchor=(0.5, -0.05), ncol=5)

    #Save figure
    fig.savefig('CorrectionsForFirstAndLastFiveIndices.pdf', bbox_inches='tight')

def randomWalks(radii, deltas):
    
    #What to plot over
    inds = [0, 65, 87, 101]
    scales = [0.01, 0.3368, 0.6615, 1]
        
    #Set up figure
    fig, axs = plt.subplots(2, 2, sharex=True, sharey=True, layout='constrained')
    
    fig.supylabel("Density Contrast ($\delta$)")
    fig.supxlabel("Radius (Comoving Mpc/h)")
    
    axs[0]
    
    
    for i in range(4):
        
        axis = axs[i//2][i%2]
        radiis = np.array(radii[inds[i]])
        deltas_list = np.array(deltas[inds[i]]) #This fetches all deltas for a given index, which is len(radii) x 100
        walks = deltas_list.T #The walks are each sphere over radius, or shape 100 x len(radii) i.e. the transpose
        
        scale = scales[i]
        axis.set_title(r"$a = " + str(scale) + r"$")
        #Sort the radii to be in a sensible order
        order = np.argsort(radiis)
        
        for walk in walks:
            axis.plot(radiis[order], walk[order])
            
    fig.savefig("RandomWalks.pdf", bbox_inches='tight')
    
def main():
    
    #When computing discrete predictions, how many steps to use
    nmax = 32
    
    #Determine normalisation using infinite-volume spectrum
    #sigma_8 = 0.828 from yt documentation
    #n=0.9632 is the spectral index according to yt legacy
    A = 0.828**2 / computeVar(8, 0.9632, 1, 0)
    
    #Generate Fourier modes for discrete method
    modes = generateModes(L, nmax)

    #For holding onto data in the format [sample_variance, radius, index, redshift, scale]
    data = []
    
    #Iterate over indexes and radii to find all available data
    for i in index_list:
        
        data.append([]) #This means that the data will be listed by index explicitly
        
        for r in radius_list:
            
            try:
                #Load the file corresponding to i and r
                with open("./data/fixedCentres_Index_"+str(i)+"_R_Variable/fixedCentres_Index_"+str(i)+"_R_Variable"+str(r)+".json", 'r') as f:
                    file_in=json.load(f)
                    
            except:
                continue
            
            #Load deltas and convert to array
            deltas=file_in['deltas']
            deltas=np.array(deltas)

            #Load redshifts and convert to scale
            redshift=file_in['redshift']
            a=np.power((1+redshift),-1)

            #Load radius
            radius=file_in['radius'].split()[0]
            
            #Compute sample variance and std dev
            variance = np.sum(np.power(deltas, 2))/(len(deltas))
            
            #Save the data to the list for processing
            data[-1].append([variance, float(radius), i, redshift, a, deltas])
            
        #Supplemental radii around 8 for sigma(8) comparison
        for r in [4, 5, 6, 7, 8, 9, 11]:
            
            try:
                #Load the file corresponding to i and r
                with open("./data/fixedCentres_Index_"+str(i)+"_R_Variable/fixedCentres_Index_"+str(i)+"_R_Variable"+str(r)+".json", 'r') as f:
                    file_in=json.load(f)
                    
            except:
                continue
            
            #Load deltas and convert to array
            deltas=file_in['deltas']
            deltas=np.array(deltas)

            #Load redshifts and convert to scale
            redshift=file_in['redshift']
            a=np.power((1+redshift),-1)

            #Load radius
            radius=file_in['radius'].split()[0]
            
            #Compute sample variance and std dev
            variance = np.sum(np.power(deltas, 2))/(len(deltas))
            
            #Save the data to the list for processing
            data[-1].append([variance, float(radius), i, redshift, a, deltas])

    #Compute predicted values for each data point available
    
    #Data storage for convenient plotting
    sample_vars = [] #sample variances
    predicted_vars_cont = [] #continuous, infinite volume
    predicted_vars_adj = [] #continuous, adjusted for finite volume
    predicted_vars_discrete = [] #discrete
    radii = []
    scales = []
    deltas = []
    
    #Iterate over index
    for i in range(len(data)):
        
        #For preserving index orderings
        sample_vars.append([])
        predicted_vars_cont.append([])
        predicted_vars_adj.append([])
        predicted_vars_discrete.append([])
        radii.append([])
        scales.append([])
        deltas.append([])
        
        #Fetch all radius measurements
        for point in data[i]:
            
            #Lower_bound = 0 is per 4.271. Setting to 2pi/100 tries to correct for modes larger than the universe. Discrete is best.
            predicted_var_cont = (growthFactor(point[3]))**2*computeVar(point[1], 0.9632, A, 0)
            predicted_var_adj = (growthFactor(point[3]))**2*computeVar(point[1], 0.9632, A, 2*np.pi/L)
            
            #Discrete finite-volume prediction
            predicted_var_discrete = (growthFactor(point[3]))**2 * computeVarDiscrete(point[1], 0.9632, A, 100, modes)
        
            #Save for plotting
            sample_vars[-1].append(point[0])
            predicted_vars_cont[-1].append(predicted_var_cont)
            predicted_vars_adj[-1].append(predicted_var_adj)
            predicted_vars_discrete[-1].append(predicted_var_discrete)
            radii[-1].append(point[1])
            scales[-1].append(point[4])
            deltas[-1].append(point[5])
    
    #Make plots of the data
    plotPredictions(sample_vars, predicted_vars_cont, predicted_vars_adj, predicted_vars_discrete, radii)
    ratioPlots(sample_vars, predicted_vars_cont, predicted_vars_discrete, radii)
    plotShells(radii, 0.9632, A, L, modes)
    gramMatrix(0, radii, sample_vars, 0.9632, A, L, modes)
    heatmaps(radii, sample_vars, predicted_vars_discrete, predicted_vars_cont)
    firstTenIndicesCorrections(radii, sample_vars, predicted_vars_discrete, predicted_vars_cont, scales)
    randomWalks(radii, deltas)
    
    #Not scientific or used for publication
    #fitBiasTerms(0, radii, sample_vars, predicted_vars_discrete, 0.9632, A, L, modes)
    
if __name__ == '__main__':
    main()
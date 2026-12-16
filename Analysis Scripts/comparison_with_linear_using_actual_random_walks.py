import numpy as np
import matplotlib.pyplot as plt
import json
from scipy.special import hyp2f1
from matplotlib.colors import PowerNorm

"""
Generate heat maps of delta over scale factor for the four applicable radius settings (10, 20, 30, 40 Mpc) with the Lambda CDM prediction.
"""

#Valid data parameters
index_list = [str(i) for i in range(102) if i not in (79,80)]
radius_list=["4", "6", "8", "16"]
scale_factors_list = [] #Fetched from data files for different indices

#Simulation Params
Omega_M = 0.285
Omega_L = 0.715

#Lambda CDM prediction defined via hypergeometric function
def deltaLCDM(a, omega_matter, omega_lambda):
    return a * hyp2f1(1/3, 1, 11/6, -(omega_lambda / omega_matter) * np.power(a, 3))

#Prepares the inputs for a given heat map in the final figure
def prepareHeatMap(radius):
    
    #Initialise storage variables
    delta_normalized=[] #The future y axis
    centers=[] #Stored for possible future use
    redshifts=[] #For possible future use
    radii=[] #For sanity checks
    scale_factors=[] #Future x axis
    
    #Load the last index to use for normalising delta against the today value
    try:
        with open("../actual_random_walks/data/fixedCentres_Index_"+str(101)+"_R_Variable/fixedCentres_Index_"+str(101)+"_R_Variable"+str(radius)+".json", 'r') as f:
            file_in=json.load(f)
            deltas=file_in['deltas']
            deltas_now=np.array(deltas)
    except:
        return [], []
    
    #Iterate over spheres at each index
    for i in index_list:
        
        #Open the file with the data for all 500 spheres
        try:
            with open("../actual_random_walks/data/fixedCentres_Index_"+str(i)+"_R_Variable/fixedCentres_Index_"+str(i)+"_R_Variable"+str(radius)+".json", 'r') as f:
                file_in=json.load(f)
                
                #Pull in deltas and normalise by the last one
                deltas=file_in['deltas']
                delta_arr=np.array(deltas)
                deltas_n = delta_arr / deltas_now
                
                #Put the normalised deltas into the saved list
                for d in deltas_n:
                    delta_normalized.append(float(d))
                
                #For each sphere, record the other file info
                for n in range(len(delta_arr)):
    
                    center=file_in['centers'][n]
                    centers.append(center)
    
                    redshift=file_in['redshift']
                    a=np.power((1+redshift),-1)
                    scale_factors.append(a)
                    redshifts.append(redshift)
                    if a not in scale_factors_list:
                        scale_factors_list.append(a)
    
                    r=file_in['radius']
                    radii.append(float(r.split()[0]))
        except:
            continue

    #Return x, y lists for the heat map
    return scale_factors, delta_normalized

#Plot heatmaps
def heatmaps():
    
    #Prepare multipanel figure
    fig, axs = plt.subplots(2, 2, sharex=True, sharey=False)
    
    fig.supxlabel(r"Scale Factor ($a$)")
    fig.supylabel(r"Density Contrast ($\delta/\delta_0$)")

    #Coordinates available in the figure
    subplot_coords = [[0,0], [0,1], [1,0], [1,1]]
    
    #Prepare for plotting by initialising everything
    for r_index in range(len(radius_list)):
        r = radius_list[r_index]
        x, y = prepareHeatMap(int(r))
    scale_factors_list.sort()
    scale_factors_array = np.array(scale_factors_list)
        
    #Prepare Lambda CDM predictions
    LCDM_predictions = [deltaLCDM(a, Omega_M, Omega_L) / deltaLCDM(1.0, Omega_M, Omega_L) for a in scale_factors_list]
        
    #Plot the LCDM predictions
    for r_index in range(len(radius_list)):
        coords = subplot_coords[r_index]
        subfig = axs[coords[0]][coords[1]]
        line, = subfig.plot(scale_factors_list, LCDM_predictions, lw=1, c="black", label=r"$\Lambda$-CDM")
    
        #Set a radial label
        subfig.set_title("R = " + str(radius_list[r_index]) + " Comoving Mpc/h", fontsize=10)
    #Loop over radii and make a heat map for each
    for r_index in range(len(radius_list)):
        
        #Prepare data for plotting
        coords = subplot_coords[r_index]
        subfig = axs[coords[0]][coords[1]]
        r = radius_list[r_index]
        x, y = prepareHeatMap(int(r))
        
        #Define bin edges
        x_bins = np.concatenate([[0], (scale_factors_array[:-1] + scale_factors_array[1:]) / 2, [1]])
        y_bins = np.linspace(0, 1.5, 31)
        
        #Calculate the unnormalised histogram
        H, xedges, yedges = np.histogram2d(x, y, bins=[x_bins, y_bins], density=False)
        
        #Normalise independently at each scale factor bin
        totals = H.sum(axis=1, keepdims=True)
        H = np.divide(H, totals, out=np.full_like(H, np.nan), where=totals > 0)
        
        #Plot the heatmap
        norm = PowerNorm(gamma=0.3, vmin=0, vmax=1)
        if r_index == 0:
            h = subfig.pcolormesh(xedges, yedges, H.T, cmap='YlOrRd', shading='flat', norm=norm)
        else:
            subfig.pcolormesh(xedges, yedges, H.T, cmap='YlOrRd', shading='flat', norm=norm)
        subfig.set_box_aspect(1)
        
    
    #Set the legend on the side according to the colouration from the actual plots
    fig.colorbar(h, ax=axs, location='right',
             label=r'Conditional Probability P($\delta|a$)')
    
    #Optional: label the LCDM predictions
    #fig.legend(handles=[line], loc='center right')
    
    plt.savefig("Delta_Over_Scale_HeatMaps_LCDM.pdf")

#Plot the median sphere walk against Lambda CDM
def medSphere():
    
    #Prepare multipanel figure
    fig, axs = plt.subplots(2, 2, sharex=True, sharey=False)
    
    fig.supxlabel("Scale Factor (a)")
    fig.supylabel(r"Density Contrast ($\delta/\delta_0$)")

    #Coordinates available in the figure
    subplot_coords = [[0,0], [0,1], [1,0], [1,1]]
    
    #Prepare for plotting by initialising everything
    for r_index in range(len(radius_list)):
        r = radius_list[r_index]
        x, y = prepareHeatMap(int(r))
        
    #Plot the LCDM predictions
    for r_index in range(len(radius_list)):
        coords = subplot_coords[r_index]
        subfig = axs[coords[0]][coords[1]]
        
        #Prepare Lambda CDM predictions
        LCDM_predictions = [deltaLCDM(a, Omega_M, Omega_L) / deltaLCDM(1.0, Omega_M, Omega_L) for a in scale_factors_list]
 
        line, = subfig.plot(scale_factors_list, LCDM_predictions, lw=1, c="black", label=r"$\Lambda$-CDM", linestyle='--')

    
    #Loop over radii and plot the averages for each
    for r_index in range(len(radius_list)):
        
        #Prepare data for plotting
        coords = subplot_coords[r_index]
        subfig = axs[coords[0]][coords[1]]
        r = radius_list[r_index]
        subfig.set_title("R = " + str(r) + " Comoving  Mpc/h", fontsize=10)
        x, y = prepareHeatMap(int(r))
        
        #Setup for median
        tmp = []
        
        #Median
        fin_x = []
        meds = []
        avs = []
        sigs = []
        for i in range(len(x)-1):
            if (x[i] == x[i+1]) and (i<len(x)-2):
                tmp.append(y[i])
            else:
                tmp.append(y[i])
                fin_x.append(x[i])
                meds.append(np.median(np.array(tmp)))
                avs.append(np.mean(np.array(tmp)))
                sigs.append(np.sqrt(np.var(np.array(tmp), ddof=1) / len(tmp)))
                tmp = []
        
        #Plot the averages
        line2, = subfig.plot(fin_x, meds, lw=1.5, c="red", label="Median behaviour")
        line3, = subfig.plot(fin_x, avs, lw=1.5, c="orange", label=r"Mean behaviour $\pm 1$ standard error")
        subfig.fill_between(fin_x, np.array(avs) - np.array(sigs), np.array(avs) + np.array(sigs), color='orange', alpha=0.15)
    
    #Label the lines
    fig.legend(handles=[line, line2, line3], loc='lower center', bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
    plt.savefig("Delta_Over_Scale_Median_LCDM.pdf", bbox_inches='tight')

#Prepare plots
def main():
    heatmaps()
    medSphere()
    
if __name__ == '__main__':
    main()

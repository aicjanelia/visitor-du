%% % %%% Make IMC Videos 
%% make a 3d rendering from "mbim" (loaded from converted imaris files)
%% uses constant colormap and constant alpha
%% can adjust color and transparency

clear all
pt=200

%% colors (pick from rgb list,this is helpful ref
%% https://www.rapidtables.com/web/color/RGB_Color.html)
red=178
green=51
blue=255


red=178
green=100
blue=100

alphaValue=1 %% 1 = no transparency, 0 = totally transparent

%% paths to mbims for each organelle:
apico = blockedImage("path/to/mbim")
IMC=blockedImage("path/to/mbim")
mito=blockedImage("path/to/mbim")
rhoptry=blockedImage("path/to/mbim")
nuclei=blockedImage("path/to/mbim")
nuclab = blockedImage('path/to/mbim')


outpath= %pathtosaveoutput
mkdir(outpath)

% Extract just the label IDs
labelIDs = T.LabelID;

numL=max(labelIDs)+1;

cmapcus(1,:)=[0,0,0];
cmapcus(3,:)=[0.8,0.8,0.8];
cmapcus(2,:)=[0.8,0.2,0.4];

amap=repmat(0.5,3,1);
amap(1)=0;
amap(3)=0;


amapimc    = repmat(0.08, (numL+1), 1);
amapimc(1) = 0;

IMCgrey = [0.2 0.2 0.2];

color  = [0/255   158/255 115/255];  
color2 = [90/255  180/255 255/255];  
color3 = [213/255 94/255  0/255  ]; 
color4 = [230/255 159/255 0/255  ]; 
color5 = [204/255 121/255 167/255];  

cmapIMC = repmat(IMCgrey, (numL+1), 1);
cmapIMC(1) = 0;
cmap1 = repmat(color, (numL+1), 1);
cmap1(1) = 0;
cmap2 = repmat(color3,(numL+1), 1); 
cmap2(1) = 0;
cmap3 = repmat(color2, (numL+1), 1);  
cmap3(1) = 0;
cmap4 = repmat(color4, (numL+1), 1);  
cmap4(1) = 0;
cmap5 = repmat(color5, (numL+1), 1);  
cmap5(1) = 0;


viewer = viewer3d;
viewer.CameraZoom       = 1.5;
viewer.BackgroundColor  = [0 0 0];
viewer.GradientColor    = [0 0 0];
% viewer.BackgroundColor  = [1 1 1];
% viewer.GradientColor    = [1 1 1];
viewer.RenderingQuality = "high";
viewer.OrientationAxes  = 'on';

renderStyle = "VolumeRendering";

mitoV = volshow(mito, Parent=viewer, ...
    RenderingStyle = renderStyle, ...
    Colormap       = cmap2, ...
    Alphamap=amap,...
    Interpolation  = "nearest"); 

nucleiV = volshow(nuclei, Parent=viewer, ...
    RenderingStyle = renderStyle, ...
    Colormap       = cmap3, ...
    Alphamap=amap,...
    Interpolation  = "nearest"); 
% 
apicoV = volshow(apico, Parent=viewer, ...
    RenderingStyle = renderStyle, ...
    Colormap       = cmap4, ...
    Alphamap=amap,...
    Interpolation  = "nearest"); 

rhoptryV = volshow(rhoptry, Parent=viewer, ...
    RenderingStyle = renderStyle, ...
    Colormap       = cmap5, ...
    Alphamap=amap,...
    Interpolation  = "nearest"); 


IMCV = volshow(IMC, Parent=viewer, ...
    RenderingStyle = renderStyle, ...
    Colormap       = cmapIMC, ...
    Alphamap=amapimc,...
    Interpolation  = "nearest"); 



fig          = ancestor(viewer.Parent, 'figure');
fig.Units    = 'pixels';
pause(pt)
exportapp(fig, fullfile(outpath, "image.png"));
% 


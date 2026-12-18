%%% if you want to clear variables and close all images:
%%% copy paste "clear all", "close all", "close all hidden" into command
%%% line

tic;

%% Input files:
impath= %path to tif series of masks
outputpath= %path to save outputs
outputname="1001_2000.mat";

%% Options:

startz=1001; %first z slice to read
stopz=1100; %last z slice to read


%% these are only for visualization. they will not impact calculations.make sure they are smaller than size of crop.
maxy=3000; % size to visualize
maxx=3000;% size to visualize
maxz=100;% size to visualize
minx=1;
miny=1;
minz=1;

%% Update these for
SaveFinalLabel=0; %once you have settings you like, save the final version
OutputsHists=0; %open histograms of volume and ratio
ReadinVolume=0; %You only need to do this once per session.
recalculatelabels=0;
secondvolumeviewer=1; %slighly slower but produces second volume viewer

%% Filter settings:
maxrat=4.5;
minvol=100;
maxvol=200000000;
minrat=0.5;

%% don't need to change below here:

if ReadinVolume==1
    disp("reading in full volume.")
    cd(impath)
    files=dir('*.tif');
    
    im3d1 = zeros(6951, 7594, 1+stopz-startz, 'int8');
    for k = startz:stopz
        impathf=fullfile(impath,files(k).name)
        im3d1(:,:,k+1-(startz)) = int8(imread(impathf));
        k
    end

    
    clear("files");
    cc=bwconncomp(im3d1);
    
    stats=regionprops3(cc,"Volume","PrincipalAxisLength","VoxelList");
    
    stats.Rat=stats.PrincipalAxisLength(:,2)./stats.PrincipalAxisLength(:,3);
end


if OutputsHists==1
    
    figure 
    histogram(stats.Rat,1000)
    title("Ratio of axes")
    
    figure 
    histogram(stats.Volume,1000)
    title("Volume")
end
% 
if recalculatelabels==1
    disp("recalculating labels")
    im3d1=zeros(size(im3d1));
    for i = 1:size(stats,1)
        voxlist = stats.VoxelList{i}; 
        i
        for v = 1:size(voxlist, 1)
                if stats.Volume(i)> minvol && stats.Volume(i)<maxvol && stats.Rat(i) < maxrat && stats.Rat(i) > minrat  %stats.Volume(i)>minvol && stats.Volume(i)<maxvol
                    im3d1(voxlist(v,2), voxlist(v,1), voxlist(v,3)) = 200;
                else
                    im3d1(voxlist(v,2), voxlist(v,1), voxlist(v,3)) = 100;
                end
        end
    end 
end

viewer = viewer3d;
viewer.CameraZoom=1;     
viewer.BackgroundColor = [1 1 1];
viewer.GradientColor = [0.2 0.2 0.2];
viewer.RenderingQuality = "high";
viewer.OrientationAxes = 'on';


Volume =volshow(im3d1(minx:maxx,miny:maxy,minz:maxz), Parent=viewer, ...
     RenderingStyle="VolumeRendering", ...
     Colormap= cool, ...
     Interpolation="nearest", ...
     DisplayRange=[50 250]);



if secondvolumeviewer==1

   newim = im3d1(minx:maxx,miny:maxy,minz:maxz);
   volumeViewer(newim);

end



if SaveFinalLabel==1
    disp("saving");
    outputsave=fullfile(outputpath,outputname);
    save(outputsave,'im3d1','minvol','maxvol','minrat','maxrat','-v7.3');
else
    disp("You told me not to save so I didn't save anything")
end

toc;


%%
%Gather user info

labelfile = %path/name to imaris file containing segmentations of interest
labelname = 'EM'; %Give this segmentation a name DON'T FORGET TO CHANGE THIS WHEN STARTING A NEW ORGANELLE, IT WILL OVERWRITE THINGS OTHERWISE!!!
cutoutdir = %location of your cutouts
% addpath("path\saveastiff_4.5")

%give the workflow/step/dataset/resolution/time-point/channel of the pixel data in the
%imaris file. Imaris uses 0-based counting

workflows = 0;
step = 3;
dataset = 0; %dataset
res = 0; %resolution level (typically 0)
tp = 0; %time point (typically 0)
ch = 0; %channel

%%
info = h5info(labelfile);
%%
% if dataset>0
%     ds = ['/Workflows/InitialImages' '/DataSet' num2str(dataset) '/ResolutionLevel ' num2str(res) '/TimePoint ' num2str(tp) '/Channel ' num2str(ch) '/Data'];
% else
%     ds = ['/Workflows/InitialImages' '/DataSet' '/ResolutionLevel ' num2str(res) '/TimePoint ' num2str(tp) '/Channel ' num2str(ch) '/Data'];
% end
ds = '/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0/Data';
dims = info.Groups(1).Groups(1).Groups(1).Groups(1).Datasets(1).Dataspace.Size;
imgr = dims(1);
imgc = dims(2);
numslices = dims(3);
%%
labeldirs = dir(fullfile(cutoutdir,'*Label_*'));
labeldirs = labeldirs([labeldirs(:).isdir]);
labeldirs = labeldirs(~ismember({labeldirs(:).name},{'.','..'}));
numdirs = length(labeldirs);
numdirs


%%
parfor a = 1:numdirs
    currdir = fullfile(labeldirs(a).folder,labeldirs(a).name)
    % disp(currdir);
    tiffilename = fullfile(currdir,[labelname '_' labeldirs(a).name '.tif']);
    if exist(tiffilename,'file')
        delete(tiffilename);
    end
    matfilename = dir(fullfile(currdir,'*ShapeProperties*.mat'));
    if length(matfilename) > 1
        disp('Skipping - more than one ShapeProperties file!')
        continue
    elseif length(matfilename)<1
        disp('Skipping - no ShapeProperties file!')
        currdir
        continue
    end
    props = load(fullfile(currdir,matfilename.name));
    props = props.props;
    cutoutbox = props.CutoutBox{1};
    cutoutbox = cutoutbox(:,[2 1 3]);
    count = diff(cutoutbox);
    cutout = uint8(h5read(labelfile,ds,cutoutbox(1,:),count));
    cutout = permute(cutout, [2 1 3]);
    saveastiff(cutout,tiffilename);
end



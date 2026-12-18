%%
%THIS SCRIPT PARSES A LABEL FILE INTO INDIVIDUAL LABEL CUTOUTS, AND DOES
%SHAPE ANALYSIS ON EACH LABELED OBJECT
%%
%STEP 1: Gather user-supplied inputs

%inputs
labelfile1 = %main label image to analyze (.ims)
cutoutdir =  %specify directory to save cutouts
cutoutborder = 40; %add "border" around each object (in pixels)
mainlabelname = 'IMC';

%get file types
[~,~,labelfile1type] = fileparts(labelfile1);



%%
%STEP 2: Get metadata for primary label file
%
%Get some metadata from label tiff stack
disp('STEP 2: getting image metadata');
switch labelfile1type
    case '.tif'
        info = imfinfo(labelfile1); %grab image metadata
        imgr = info(1).Height; %get img height (rows)
        imgc = info(1).Width; %get img width (cols)
        imgdesc = info.ImageDescription; %read ImageJ header info
        [~, slicesindx] = regexp(imgdesc,'slices='); 
        unitindx = regexp(imgdesc,'unit='); 
        numslices = str2double(string(imgdesc((slicesindx+1):(unitindx-1)))); %get number of slices
    case '.h5'
        h5inf = h5info(labelfile1);
        ds = ['/' h5inf.Datasets.Name];
        dims = h5inf.Datasets.Dataspace.Size;
        imgr = dims(1);
        imgc = dims(2);
        numslices = dims(3);
    case '.ims'
        info = h5info(labelfile1);
        try
            dataset = 0;
            res = 0;
            tp = 0;
            ch = 0;
            if dataset>0
                ds = ['/DataSet' num2str(dataset) '/ResolutionLevel ' num2str(res) '/TimePoint ' num2str(tp) '/Channel ' num2str(ch) '/Data'];
            else
                ds = ['/DataSet/ResolutionLevel ' num2str(res) '/TimePoint ' num2str(tp) '/Channel ' num2str(ch) '/Data'];
            end
            dims = info.Groups(dataset+1).Groups(res+1).Groups(tp+1).Groups(ch+1).Datasets(1).Dataspace.Size;
            imgr = dims(1);
            imgc = dims(2);
            numslices = dims(3);
        catch
            ds = '/Workflows/Workflow0/Step1/DataSet/ResolutionLevel 0/TimePoint 0/Channel 1/Data';
            foo = info.Groups(2).Groups(1).Groups(3).Groups(2).Attributes;
            imgrstring = foo(12).Value; 
            imgr = str2double((vertcat(imgrstring{:}))');
            imgcstring = foo(16).Value;
            imgc = str2double((vertcat(imgcstring{:}))');
            imgzstring = foo(21).Value;
            numslices = str2double((vertcat(imgzstring{:}))');
        end
end


%%
%STEP 3: go through each slice, identify which labels are present and their
%location within the slice
SliceLabels = cell(numslices,1);
parfor a = 1:numslices
    disp(['STEP 3: Finding Labels in Slice ' num2str(a) ' of ' num2str(numslices)])
    sliceindex = sprintf('%05d',a);
    switch labelfile1type
        case '.tif'
            slicetest = tiffreadVolume(labelfile1,"PixelRegion",{[1 inf], [1 inf], [a a]});
        case '.h5'
            slicetest = h5read(labelfile1,ds,[1 1 a],[inf inf 1]);
        case '.ims'
            slicetest = (h5read(labelfile1,ds,[1 1 a],[inf inf 1]))';
    end
    uniqueraw = unique(slicetest(:));
    uniqueraw(uniqueraw == 0) = [];
    SliceLabels{a} = uniqueraw;
    Label = []; Rows = []; Columns = []; Slice = [];
    LabelSliceTable = table(Label,Rows,Columns,Slice); 
    for b = 1:length(uniqueraw)
        currlabel = uniqueraw(b);
        [Rows,Columns] = find(slicetest == currlabel);
        Label = repmat(currlabel,length(Rows),1);
        Slice = repmat(a,length(Rows),1);
        currTable = table(Label,Rows,Columns,Slice);
        LabelSliceTable = [LabelSliceTable; currTable];
    end
    matfilename = ['LabelPositions_Slice_' sliceindex '.mat'];
    % varname = 'LabelSliceTable';
    % saveslicelabels(cutoutdir,matfilename,varname);
    save(fullfile(cutoutdir,matfilename),"LabelSliceTable",'-v7.3','-fromstruct',struct('LabelSliceTable',LabelSliceTable));
end
save(fullfile(cutoutdir,'LabelsPerSlice.mat'),"SliceLabels",'-v7.3');
%%
%STEP 4: find all unique labels in the dataset
disp('STEP 4: Finding all unique labels in dataset');
isEmptyCells = cellfun(@isempty, SliceLabels);
emptyCellIndices = find(isEmptyCells);
SliceLabels(emptyCellIndices) = {uint16(0)};
labellistfull = cell2mat(SliceLabels);
Labels = unique(labellistfull);
Labels(Labels == 0) = [];
numlabels = length(Labels);
disp(['Found ' num2str(numlabels) ' unique Labels']);
%%
%STEP 5: find which slices contain each label
LabelsSlice = cell(numlabels,1);
for a = 1:numlabels
    currlabel = Labels(a);
    disp(['STEP 5: Finding all slices corresponding to Label ' num2str(a) ' of ' num2str(numlabels)]);
    inslice = zeros(numslices,1);
    parfor b = 1:numslices
        currSliceLabel = SliceLabels{b};
        inslice(b) = any(currSliceLabel == currlabel);
    end
    whichslices = find(inslice);
    LabelsSlice{a} = whichslices;
end

%%
%STEP 6: concatinate pixel positions across slices for each label, and make/save to sub-directory
leadingzeros = ceil(log10(numlabels));
sprintfstr = ['%0' num2str(leadingzeros) 'd'];
LabelPositionsMatFiles = dir(fullfile(cutoutdir,'LabelPositions_Slice*.mat'));
parfor a = 1:numlabels
    currlabel = Labels(a);
    disp(['STEP 6: Concatinating pixel position data for Label ' num2str(a) ' of ' num2str(numlabels)]);
    labelindexstr = sprintf(sprintfstr,currlabel);
    SearchSlices = LabelsSlice{a};
    LabelPixelPositions = cell(length(SearchSlices),1); 
    for b = 1:length(SearchSlices)
        %disp(b)
        tablefilename = fullfile(LabelPositionsMatFiles(SearchSlices(b)).folder,LabelPositionsMatFiles(SearchSlices(b)).name); %#ok<PFBNS>
        currtable = load(tablefilename);
        currtable = currtable.LabelSliceTable;
        labelrows = find(currtable.Label == currlabel);
        Label = table2array(currtable(labelrows,1));
        Rows = table2array(currtable(labelrows,2));
        Columns = table2array(currtable(labelrows,3));
        Slice = table2array(currtable(labelrows,4));
        LabelPixelPositions{b} = [Label Rows Columns Slice];
    end
    LabelPixelPositions = cell2mat(LabelPixelPositions);
    subdirname = fullfile(cutoutdir,['Label_' labelindexstr]);
    mkdir(subdirname);
    save(fullfile(subdirname,'PixelPositions.mat'),'LabelPixelPositions','-v7.3','-fromstruct',struct('LabelPixelPositions',LabelPixelPositions));
end

%%
%STEP 7: Now make/save cutouts and do shape analysis, save results
labeldirs = dir(cutoutdir);
labeldirs = labeldirs([labeldirs(:).isdir]);
labeldirs = labeldirs(~ismember({labeldirs(:).name},{'.','..'}));
numdirs = length(labeldirs);
sizethresh = inf; %in case there are duplicate labels, we can put a size threshold on objects to ignore them 
%%

for a = 1:numdirs
    disp(['STEP 7: cutting out and analyzing label ' num2str(a) ' of ' num2str(numdirs)]);
    currdir = fullfile(labeldirs(a).folder,labeldirs(a).name);
    matfilelist = dir(fullfile(currdir,'*PixelPositions*.mat'));
    % if size(matfilelist,1) > 1
    %     disp('multiple .mat files found, skipping!')
    %     continue
    % end
    matfilename = fullfile(matfilelist.folder,matfilelist.name);
    pixelpositions = load(matfilename);
    pixelpositions = pixelpositions.LabelPixelPositions;
    currlabel = pixelpositions(1,1);
    isborder = 0;
    
    minr = min(pixelpositions(:,2))-cutoutborder;    
    if minr < 1
       minr = 1;
       isborder = 1;
    end

    maxr = max(pixelpositions(:,2))+cutoutborder;
    if maxr > imgr
       maxr = imgr;
       isborder = 1;
    end

    minc = min(pixelpositions(:,3))-cutoutborder;
    if minc < 1
        minc = 1;
        isborder = 1;
    end

    maxc = max(pixelpositions(:,3))+cutoutborder;
    if maxc > imgc
        maxc = imgc;
        isborder = 1;
    end

    minz = min(pixelpositions(:,4))-cutoutborder;
    if minz < 1
        minz = 1;
        isborder = 1;
    end

    maxz = max(pixelpositions(:,4))+cutoutborder;
    if maxz > numslices
        maxz = numslices;
        isborder = 1;
    end

    minr = double(minr);
    maxr = double(maxr);
    minc = double(minc);
    maxc = double(maxc);
    minz = double(minz);
    maxz = double(maxz);
    cutoutbox = [minr minc minz; maxr maxc maxz];
    maxextent = max(diff(cutoutbox));
    if maxextent > sizethresh
        disp('Object too big! Check label file!!');
        txtfilename = fullfile(labeldirs(a).folder,labeldirs(a).name,'bad_label.txt');
        fid = fopen(txtfilename,'w');
        fclose(fid);
        continue
    end

    %cut out and save
    switch labelfile1type
        case '.tif'
            cutout = tiffreadVolume(labelfile1,"PixelRegion",{[minr maxr],[minc maxc],[minz maxz]}); %cutout of main label file
        case '.h5'
            count = [maxr maxc maxz] - [minr minc minz];
            cutout = h5read(labelfile1,ds,[minr minc minz],count);
        case '.ims'
            count = [maxr maxc maxz] - [minr minc minz];
            cutout = h5read(labelfile1,ds,[minr minc minz],count);
            %cutout = h5read(labelfile1,ds,[minc minr minz],[count(2) count(1) count(3)]);
    end
    cutout(cutout ~= currlabel) = 0; %remove bits of other labels if they are in the cutout


    tiffile1name = fullfile(labeldirs(a).folder,labeldirs(a).name,[mainlabelname '_' labeldirs(a).name '.tif']);

    if exist(tiffile1name,'file')
        delete(tiffile1name);
    end

    saveastiff(cutout,tiffile1name); %save cutouts

    %do some shape analysis
    props = regionprops3(logical(cutout),'PrincipalAxisLength','Orientation','SurfaceArea','Volume');
    if size(props,1) > 1
          props = props(props.Volume == max(props.Volume),:); %throw away any small disconnected chunks
    end

    props.COM = mean(pixelpositions(:,2:4)); %use global COM
    props.CutoutBox = {cutoutbox};
    props.isborder = isborder;
    propsfilename = fullfile(labeldirs(a).folder,labeldirs(a).name,'ShapeProperties.mat');
    if exist(propsfilename,'file')
        delete(propsfilename)
    end
    save(propsfilename,'props','-v7.3','-fromstruct',struct('props',props));
end





















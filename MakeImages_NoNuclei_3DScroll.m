clear all
close all
clc
%% reads in EM + label one at a time, opens downsampled scrollable image
%% prompts for checking if nucleus is really there or not, opens next image, etc. Once through all labels or if you hit "stop"
%% Proofread table will be saved

%%INPUTS:
cutoutdir=% path to directory containing cutouts flagged as having no nuclei 
outDir= % wherever you want to save output proofread spreadsheet
tabledir=%path to resultsall_Organelles_combined table
%downsample options (speeds stuff up)
spatialFactor = 2; %xy downsample
zStride       = 2; %z downsample

%everything else:
T=readtable(tabledir);

T=T(T.Nuclei_InstanceCount==0,:);

Labels=T.LabelID;




starta=1;
stopa=length(Labels);
stepa=1; %open ever label, stepa=2 opens every other etc
for a = starta:stepa:stopa
    hFig = [];
    try
        folder=sprintf('Label_%04d',Labels(a));
        disp(folder)
        labeldir = fullfile(cutoutdir,folder);

        imcname = sprintf('IMC_Label_%04d.tif',Labels(a));
        IMC = dir(fullfile(labeldir,imcname));
        EM  = dir(fullfile(labeldir,'*EM*.tif'));

        IMCpath = fullfile(labeldir, IMC.name);
        EMPath  = fullfile(labeldir, EM.name);

        %% Load the volumes page by page, downsampling in X/Y/Z as we go
        info     = imfinfo(EMPath);
        numPages = length(info);
        zIdx     = 1:zStride:numPages;
        rowIdx   = 1:spatialFactor:info(1).Height;
        colIdx   = 1:spatialFactor:info(1).Width;

        EMvol  = zeros(numel(rowIdx), numel(colIdx), numel(zIdx), 'uint8');
        IMCvol = false(numel(rowIdx), numel(colIdx), numel(zIdx));
        for k = 1:numel(zIdx)
            emPage  = imread(EMPath, zIdx(k));
            imcPage = imread(IMCpath, zIdx(k));
            EMvol(:,:,k)  = emPage(rowIdx, colIdx);
            IMCvol(:,:,k) = imcPage(rowIdx, colIdx) > 0;
        end

        %% Normalize EM intensity once over the whole volume so contrast
        % is consistent from slice to slice while scrolling
        emMin = double(min(EMvol(:)));
        emMax = double(max(EMvol(:)));
        if emMax == emMin
            emMax = emMin + 1; % avoid divide-by-zero on a blank volume
        end

        %% Build the RGB overlay volume slice-by-slice (H x W x Z x 3, as sliceViewer expects).
        % Blend manually instead of calling labeloverlay per slice --
        % labeloverlay's per-call validation/colormap overhead adds up
        % over hundreds of slices; a plain alpha blend is equivalent here
        % since the mask is just a solid color at fixed transparency.
        alpha   = 0.6;
        color   = [1 0 0]; % red
        overlayVol = zeros(numel(rowIdx), numel(colIdx), numel(zIdx), 3, 'uint8');
        for k = 1:numel(zIdx)
            emNorm    = (double(EMvol(:,:,k)) - emMin) / (emMax - emMin);
            maskSlice = double(IMCvol(:,:,k)) * alpha;
            blended   = zeros(size(emNorm,1), size(emNorm,2), 3);
            for c = 1:3
                blended(:,:,c) = emNorm .* (1 - maskSlice) + color(c) .* maskSlice;
            end
            overlayVol(:,:,k,:) = reshape(im2uint8(blended), [size(emNorm,1), size(emNorm,2), 1, 3]);
        end

        %% Show it in a scrollable 3D viewer; block until the user closes it
        hFig = figure('Name', sprintf('%s (scroll through slices, close window to continue)', folder), ...
            'NumberTitle', 'off');
        sliceViewer(overlayVol, 'Parent', hFig);

        uiwait(hFig);
    catch ME
        warning('Label %04d failed: %s', Labels(a), ME.message);
        if ~isempty(hFig) && isvalid(hFig)
            close(hFig);
        end
    end

    choice2 = questdlg(sprintf('Is there really a nucleus here?', a+1, length(Labels)), ...
        'Yes','No');
    if strcmp(choice2, 'Yes')
        T.Nuclei_InstanceCount(a)=1;
    end

    %% prompt to move on to the next label
    if a < length(Labels)
        choice = questdlg(sprintf('Open next overlay (%d of %d)?', a+1, length(Labels)), ...
            'Continue?', 'Next', 'Stop', 'Next');
        if isempty(choice) || strcmp(choice, 'Stop')
            fname = fullfile(outDir, sprintf('ProofreadT%d_%d_%d.csv', starta, stepa, a));
            writetable(T, fname);
            break
        end
    end
end
fname = fullfile(outDir, sprintf('ProofreadT%d_%d_%d.csv', starta, stepa, stopa));
writetable(T, fname);
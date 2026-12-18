clear all
close all
tic
scale=1;
impath= % path to input tif series (IMC) 
maskpath= % path to capsule mask tif series

slicesm=dir(fullfile(maskpath,"*.tif"));
slicesi=dir(fullfile(impath,"*.tif"));
outdir=% path to save output 
mkdir(outdir)
SE = strel('disk', 7);
SE2 = strel('disk', 70);
numPages=7840;
% vol=double(zeros(1738,1899,7840/4));
coarsepath="path\to\CapsuleCleanedz.tif";
zstep=8; % 7840 slices / 980 coarse pages
numCoarse=numPages/zstep;
if isempty(gcp('nocreate')), parpool(4); end % adjust to available RAM 
% each worker handles one coarse page (= zstep consecutive slices), reading it once
parfor pg=1:numCoarse
    coarse=flip(imread(coarsepath,'Index',pg),1)>0;
    for a=(pg-1)*zstep+1:pg*zstep
        currsl = fullfile(maskpath,slicesm(a).name);
        imsl = fullfile(impath,slicesi(a).name);
        im=imread(imsl);

        mask=imread(currsl);
        mask=mask>0;
        mask=labelmatrix(bwconncomp(mask,4));
        mask=flip(mask,1);

        % exclude boundary junk using the coarse (8x downsampled) cleaned stack
        mask=mask.*cast(imresize(coarse,size(mask),'nearest'),class(mask));
        mask=imerode(mask,SE2);

        im=imgaussfilt(im,3)<35100;

        % binary ops only; labels re-applied afterwards
        bw=im & (mask>0);
        bw2=imopen(bw,SE);

        % only keep components larger than 100 pixels
        keep=bwareafilt(bw2,[101 Inf],4);
        SPB3=mask.*cast(keep,class(mask));

        outname=fullfile(outdir,sprintf("SporoblastSlice_%04d.tif",a));
        imwrite(SPB3,outname,compression='lzw');
    end
end

toc

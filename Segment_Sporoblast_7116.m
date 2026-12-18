clear all
close all
tic
scale=1;
impath= % path to input tif series (IMC) 
maskpath= % path to capsule mask tif series
slicesm=dir(fullfile(maskpath,"img*"));
slicesi=dir(fullfile(impath,"Du*"));
outdir=% path to save output 
mkdir(outdir)
SE = strel('disk', 7);
numPages=7840;
% vol=double(zeros(1738,1899,7840/4));
i=0;



for a=1:numPages
    i=a%i+1            
            currsl = fullfile(maskpath,slicesm(a).name);

            imsl = fullfile(impath,slicesi(a).name);
            % im=imresize(imread(imsl),scale);
            im=imread(imsl);

            mask=imread(currsl);% imresize(imread(currsl),scale);
            mask=mask(1:7100,1:7600)>0;
            % label with smallest integer type (uint8/16/32), no double conversion
            mask=labelmatrix(bwconncomp(mask,4));
            mask=flip(mask,1);

            im=imgaussfilt(im,3)<35180;
            % im=imgaussfilt(im,3)<35100;

            % binary ops only; labels re-applied afterwards
            bw=im & (mask>0);
            SPB=mask.*cast(bw,class(mask));
            bw2=imopen(bw,SE);
            keep=bwareafilt(bw2,40,'largest',4);
            SPB3=mask.*cast(keep,class(mask));
            outname=fullfile(outdir,sprintf("SporoblastSlice_%04d.tif",i));
            imwrite(SPB3,outname,compression='lzw');

        end

toc

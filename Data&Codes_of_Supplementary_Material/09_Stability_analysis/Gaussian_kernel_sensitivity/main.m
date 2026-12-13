% Read the unsmoothed and reference polar fields from 08; coordinates from 06.
compareKernels(fileparts(mfilename('fullpath')));

function compareKernels(here)
root=fileparts(fileparts(here));
fieldDir=fullfile(root,'08_polar&domain&POP'); addpath(fieldDir);
m=load(fullfile(root,'06_final_coordinates','Model_output_02_Final_model.mat'),'Blat_final','B_tr_rep');
f=load(fullfile(fieldDir,'output','polar_field.mat'),'vectors','raw_displacement_pixel','pixel_A');
xyz=pmn.lattice(m.Blat_final);
wide=pmn.neighbors(xyz,8,0.455*8.1)*f.raw_displacement_pixel;
POP_wide=sum(wide.*(pmn.neighbors(xyz,6,Inf)*wide),2);
pos_A=(double(m.B_tr_rep)+2)/3*f.pixel_A;
% Append the raw field after the two established columns.
raw=f.raw_displacement_pixel;
unit=[f.vectors./vecnorm(f.vectors,2,2),wide./vecnorm(wide,2,2),raw./vecnorm(raw,2,2)];
edges=(0:600)'*(200/999); N=size(xyz,1); nb=numel(edges)-1;
curves=zeros(nb,3);
ordered_pairs=zeros(nb,1); active_centers=zeros(nb,1);
% Center-weighted ordered pairs. Empty shells contribute zero at that center.
for first=1:32:N
    sites=first:min(first+31,N);
    dist=pdist2(pos_A,pos_A(sites,:),'euclidean');
    bins=ceil(dist/(200/999));
    keep=dist>0 & bins<=nb;
    group=bins+(0:numel(sites)-1)*nb;
    group=group(keep);
    counts=accumarray(group,1,[nb*numel(sites),1]);
    shellCounts=reshape(counts,nb,[]);
    ordered_pairs=ordered_pairs+sum(shellCounts,2);
    active_centers=active_centers+sum(shellCounts>0,2);
    for k=1:3
        cols=(k-1)*3+(1:3);
        dotProducts=unit(:,cols)*unit(sites,cols)';
        totals=accumarray(group,dotProducts(keep),size(counts));
        perCenter=reshape(totals./max(counts,1),nb,[]);
        curves(:,k)=curves(:,k)+sum(perCenter,2);
    end
end
curves=curves/N; r_A=edges(1:end-1);
xi=zeros(1,3);
peakMask=zeros(nb,3);
envelope=NaN(nb,3);
model=@(p,x)p(1)*exp(-x/p(2))+p(3);
for k=1:3
    window=10:599;
    [~,loc]=findpeaks(curves(window,k)); idx=window(loc);
    if k==3
        % Use the submitted fit range for the unsmoothed profile.
        idx=idx(r_A(idx)>=4);
    end
    fit=lsqcurvefit(model,[1 30 0],r_A(idx),curves(idx,k),...
        [0 1e-8 -1],[Inf Inf Inf],optimoptions('lsqcurvefit','Display','off','FunctionTolerance',1e-13));
    xi(k)=fit(2);
    peakMask(idx,k)=1;
    span=idx(1):idx(end);
    envelope(span,k)=model(fit,r_A(span));
end
F=curves(:,1:2); xi_A=xi(1:2);
F_unsmoothed=curves(:,3); xi_A_unsmoothed=xi(3);
kernel_diameter_nm=[1.20 (2*sqrt(8)+1)*0.4];
out=fullfile(here,'output'); if ~isfolder(out), mkdir(out); end
save(fullfile(out,'gaussian_comparison.mat'),'kernel_diameter_nm','r_A','F','xi_A','POP_wide','F_unsmoothed','xi_A_unsmoothed');
figureData=table(r_A,edges(2:end),ordered_pairs,active_centers,...
    curves(:,3),peakMask(:,3),envelope(:,3),curves(:,1),peakMask(:,1),envelope(:,1),...
    curves(:,2),peakMask(:,2),envelope(:,2),'VariableNames',...
    {'r_left_A_fit','r_right_A_curve','ordered_pairs','active_centers',...
     'F_unsmoothed','is_fit_peak_unsmoothed','fit_envelope_unsmoothed',...
     'F_d1p200nm','is_fit_peak_d1p200nm','fit_envelope_d1p200nm',...
     'F_d2p663nm','is_fit_peak_d2p663nm','fit_envelope_d2p663nm'});
writetable(figureData,fullfile(out,'Fig_S12B_Fr_reproduced.csv'));
fprintf('Correlation lengths (Angstrom), unsmoothed / 1.20 nm / 2.66 nm: %.5f / %.5f / %.5f.\n',...
    xi_A_unsmoothed,xi_A);
end

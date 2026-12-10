clear
load('structureData.mat')
load('Correlation_map.mat')
Model_PtTe2_Origin_Direction=matfile("Final_model_PMN30PT.mat");
B_pos=Model_PtTe2_Origin_Direction.B_tr_rep;
B_atomtype=importdata("0713_Clocal_class_Intens_PMN30PT.mat").local_class_atomtype;% 28 仅用于测试，之后还需要专门调整
B_atomtype(B_atomtype==1)=41;%+5
B_atomtype(B_atomtype==2)=12;%+2
B_atomtype(B_atomtype==3)=22;%+4
new_D=importdata('cutoff_Dcell.mat');
POP_D=importdata('cutoff_POPcell.mat');
D_core=importdata('new_POPcore_cell.mat');
c_Dmap=importdata('D_map.mat');
res=0.3079;
% A_pos=(A_pos+2)/3 *res;
B_pos=(B_pos+2)/3 *res;
%% 确定畴的极化强度排序，造四维数组存分畴结果
% 我想看各个畴的原子数量和平均极化强度，然后找大，强畴的交界区域，画相应的极化矢量场和cmap
c_Dmap=permute(c_Dmap,[1 3 2]);
use_BLI=use_BLI(:,[1 3 2]);
B_pos=B_pos(:,[1 3 2]);
use_polar=-use_polar(:,[1 3 2]);
use_polar_rot(:,1)=use_polar(:,1)*cos(pi/4)+use_polar(:,2)*cos(pi/4);
use_polar_rot(:,2)=use_polar(:,1)*sin(pi/4)-use_polar(:,2)*sin(pi/4);
use_polar_rot(:,3)=use_polar(:,3);

B_pos_rot(:,1)=B_pos(:,1)*cos(pi/4)+B_pos(:,2)*cos(pi/4);
B_pos_rot(:,2)=B_pos(:,1)*sin(pi/4)-B_pos(:,2)*sin(pi/4);
B_pos_rot(:,3)=B_pos(:,3);
% B_pos_rot(:,1)

myinfo=zeros(60,3);
Domain_color=zeros(60,3);
for i=1:size(new_D,2)
    ind=new_D{i};
    curr_pop=POP_D{i};
    myinfo(i,1)=size(ind,2);
    myinfo(i,2)=mean(vecnorm(use_polar(ind,:),2,2));
    myinfo(i,3)=i;
    use_BLI(ind,4)=i;
    use_BLI(ind,5)=curr_pop;
    Domain_color(i,:)=mean(use_polar(ind,:));
end
Domain_color=Domain_color./vecnorm(Domain_color,2,2);
Domain_color=Domain_color/2+1/2;
[B,I]=sort(myinfo(:,1),'descend');
myinfo_order=myinfo(I,:);
%% radial dipole-dipole spatial correlation
% use_polar_rot=rand(size(use_polar_rot));
use_polar_rot_norm=(use_polar_rot./vecnorm(use_polar_rot,2,2));
% use_polar_rot_norm=rand(size(use_polar_rot));
B_pos_rot_gpu=(B_pos_rot);
pd=squareform(pdist(B_pos_rot_gpu));


B_pos_rot_gpu_rep=shiftdim(B_pos_rot_gpu,-1);
B_pos_rot_gpu_rep=repmat(B_pos_rot_gpu_rep,size(B_pos_rot_gpu_rep,2),1,1);
B_pos_rot_gpu_rep_l=reshape(B_pos_rot_gpu_rep,[],3);
use_polar_rot_norm_rep=shiftdim(use_polar_rot_norm,-1);
use_polar_rot_norm_rep=repmat(use_polar_rot_norm_rep,size(use_polar_rot_norm_rep,2),1,1);
use_polar_rot_norm_rep_l=reshape(use_polar_rot_norm_rep,[],3);

ttB=permute(B_pos_rot_gpu_rep,[2 1 3]);
ttB=reshape(ttB,[],3);
ttP=permute(use_polar_rot_norm_rep,[2 1 3]);
ttP=reshape(ttP,[],3);
%% sparse F(r)
dr=linspace(0,200,1000);
tic
Fr=zeros(numel(dr)-1,1);
Lr=zeros(numel(dr)-1,1);
% 检查是否有并行池存在
%     parpool(6);              % 如果没有，则启动 6 个工作者的并行池

% WaitMessage = parfor_wait(numel(dr)-1, 'Waitbar', true);
for ptr=1:numel(dr)-1
      disp(ptr)
%        WaitMessage.Send;
ind_all=(pd>dr(ptr)&pd<=dr(ptr+1));
qset=find(any(ind_all));
if numel(qset)==0
    continue
end
n_i_r=sum(ind_all,2);
n_i_r=cell2mat(arrayfun(@(x) repmat(x,x,1),(n_i_r),'Uni',0));
Myind=find(reshape(ind_all,1,[]));
% r_j=B_pos_rot_gpu_rep(repmat(ind_all,1,1,3));
% r_j=B_pos_rot_gpu_rep_l(Myind,:);
% r_i=ttB(Myind,:);
% r_i=permute(r_i,[2 1 3]);
% r_ij=r_j-r_i;
% r_ij=r_ij./vecnorm(r_ij,2,2);
% r_ij(isnan(r_ij))=0;

mu_i=ttP(Myind,:);
mu_j=use_polar_rot_norm_rep_l(Myind,:);

% q1=sum(mu_i.*r_ij,2);
% q2=sum(mu_j.*r_ij,2);
ires=sum(mu_i.*mu_j,2);
ires=ires./n_i_r;
drres=sum(ires(~isnan(ires)));
Fr(ptr)=drres;  


r_j=B_pos_rot_gpu_rep_l(Myind,:);

r_i=ttB(Myind,:);
% r_i=permute(r_i,[2 1 3]);
r_ij=r_j-r_i;
r_ij=r_ij./vecnorm(r_ij,2,2);
q1=sum(mu_i.*r_ij,2);
q2=sum(mu_j.*r_ij,2);
ires=sum(q1.*q2,2);
ires=ires./n_i_r;
drres=sum(ires(~isnan(ires)));
Lr(ptr)=drres;  


% a=0;
% drres=0;
% parfor ik=1:size(qset,2)
%     i=qset(ik);
%     ind=ind_all(i,:)  ;
%     n_i_r=sum(ind~=0);
%     if n_i_r==0
%         continue
%     end
%     r_ij=B_pos_rot_gpu(ind,:)-B_pos_rot_gpu(i,:);
%     r_ij=r_ij./vecnorm(r_ij,2,2);
%     mu_i=use_polar_rot_norm(i,:);
%     q1=sum(mu_i.*r_ij,2);
% %     q1=mu_i*r_ij';
%     mu_j=use_polar_rot_norm(ind,:);
%     q2=sum(mu_j.*r_ij,2);
% %     q2=mu_j*r_ij';
%     ires=q1'*q2;
%     drres=drres+ires/n_i_r;
% end

end
Fr=Fr/size(use_polar_rot_norm,1);
Lr=Lr/size(use_polar_rot_norm,1);
% WaitMessage.Destroy
save('FrLr0816_0_200.mat','Lr','Fr','dr')
toc
%%
figure
save('Fr0802_0_100_01.mat','Fr')
plot(dr(1:end-1),Fr)
ylabel('F(r)')
xlabel('R(angstrom)')
title('F(r)')
%% Exponential decay 

[pks, locs] = findpeaks(Fr(10:599), dr(10:599));
% ptr=60:600;
myfun=@(x) x(1)*exp(-locs'/x(2))+x(3)-pks;
x0=[1 30 0];
lb=[0 0 -1];
ub=[inf inf inf];
x=lsqnonlin(myfun,x0,lb,ub)

figure
hold on
box on
% plot(locs,pks,'-o')
plot(dr(2:600),Fr(1:599),locs,myfun(x)+pks,'r-')
%% longitudinal dipole-dipole spatial correlation function

%% sparse L(r)

Lr=zeros(numel(dr)-1,1);

%%
tic
for ptr=1:numel(dr)-1
      disp(ptr)
ind_all=(pd>dr(ptr)&pd<=dr(ptr+1));
qset=find(any(ind_all));
if numel(qset)==0
    continue
end
n_i_r=sum(ind_all,2);
n_i_r=cell2mat(arrayfun(@(x) repmat(x,x,1),(n_i_r),'Uni',0));
Myind=find(reshape(ind_all,1,[]));
% r_j=B_pos_rot_gpu_rep(repmat(ind_all,1,1,3));
r_j=B_pos_rot_gpu_rep_l(Myind,:);

r_i=ttB(Myind,:);
% r_i=permute(r_i,[2 1 3]);
r_ij=r_j-r_i;
r_ij=r_ij./vecnorm(r_ij,2,2);
% r_ij(isnan(r_ij))=0;

mu_i=ttP(Myind,:);
mu_j=use_polar_rot_norm_rep_l(Myind,:);

q1=sum(mu_i.*r_ij,2);
q2=sum(mu_j.*r_ij,2);
ires=sum(q1.*q2,2);
ires=ires./n_i_r;
drres=sum(ires(~isnan(ires)));
Lr(ptr)=drres;  
end
Lr=Lr/size(use_polar_rot_norm,1);
toc


%% L(r) use cellfun
% pdcell=mat2cell(pd,ones(size(pd,1),1));
%%
%%
% tic
% wrapper=@(ipdcell)get_iLr(ipdcell,B_pos_rot_gpu,use_polar_rot_norm);
% Lr=cellfun(wrapper,pdcell,'UniformOutput',0);
% toc
%%
figure
plot(dr(1:end-1),Lr)
save('Lr0802_0_100_01.mat','Lr')
ylabel('L(r)')
xlabel('R(angstrom)')
title('L(r)')
%% L(r) &F(r) 合并
figure
yyaxis left
plot(dr(18:end-1),Fr(18:end))
ylabel('F(r)',FontName='Arial')
yyaxis right
ylim([0 0.8])
plot(dr(18:end-1),Lr(18:end))

ylabel('L(r)',FontName='Arial')
ylim([0 0.25])
xlabel('r(angstrom)')
xlim([0 120])
% savefig(gcf,'./figure3_0801_statistics/FrLr_0_100.fig')
% exportgraphics(gcf,sprintf('./figure3_0801_statistics/FrLr.pdf'),'BackgroundColor','white','ContentType','image','Resolution',1000)
% print('./figure2&3_0818/fig2/FrLr_0_120_rectangle','-dpdf','-r0')
print('./figure2&3_0818/fig2/FrLr_0_120_square','-dpdf','-r0')
%% 分别
figure
% yyaxis left
plot(dr(18:end-1),Fr(18:end))
ylabel('F(r)',FontName='Arial')
% yyaxis right
ylim([0 0.8])
xlim([0 20])
xlabel('r(angstrom)')
print('./figure2&3_0818/fig2/Fr_0_20','-dpdf','-r0')
% print('./figure2&3_0818/fig2/Fr_0_120','-dpdf','-r0')
%%
figure
plot(dr(18:end-1),Lr(18:end))
ylabel('L(r)',FontName='Arial')
ylim([0 0.25])
xlabel('r(angstrom)')
xlim([0 120])
% savefig(gcf,'./figure3_0801_statistics/FrLr_0_100.fig')
% exportgraphics(gcf,sprintf('./figure3_0801_statistics/FrLr.pdf'),'BackgroundColor','white','ContentType','image','Resolution',1000)
print('./figure2&3_0818/fig2/Lr_0_120','-dpdf','-r0')
%% 求峰位对应格点值
a=4.15;
b=4.15;
c=3.94;
[Xq,Yq,Zq]=meshgrid(0:10,0:10,0:10);
ppos=[a*Xq(:) b*Yq(:) c*Zq(:)];
pd=pdist2([a*5,b*5,c*5],ppos);
[B,I]=sort(pd);
[U,I2]=unique(B);
IU=I(I2);
difpos=ppos(IU,:)-[a*5,b*5,c*5];
difpos(:,1)=difpos(:,1)/a;
difpos(:,2)=difpos(:,2)/b;
difpos(:,3)=difpos(:,3)/c;
difpos(:,4)=U';
save('difpos_lattic.mat',"difpos")






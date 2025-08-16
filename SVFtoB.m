clc; clear; close all;

%% Load stereo calibration
load('D:\Vision Research\CBoard\stereoParams.mat');
disp('✅ Stereo parameters loaded.');

%% Select video pair
cam1Video = 'D:\SV\cam1\1 (1).mp4';
cam2Video = 'D:\SV\cam2\1 (1).mp4';

vid1 = VideoReader(cam1Video);
vid2 = VideoReader(cam2Video);

nFrames = min(vid1.NumFrames, vid2.NumFrames);

%% Initialize background subtractors
fg1 = vision.ForegroundDetector('NumGaussians', 3, 'NumTrainingFrames', 30);
fg2 = vision.ForegroundDetector('NumGaussians', 3, 'NumTrainingFrames', 30);

% Pretrain background model
disp('📌 Pretraining background model...');
for i = 1:30
    frame1 = rgb2gray(read(vid1, i));
    frame2 = rgb2gray(read(vid2, i));
    step(fg1, frame1);
    step(fg2, frame2);
end

%% Initialize point storage
points1_bird1 = [];
points2_bird1 = [];
points1_bird2 = [];
points2_bird2 = [];

%% Detect motion and extract centroids
disp('🎯 Detecting two bird motions and extracting centroids...');
for i = 1:nFrames
    frame1 = rgb2gray(read(vid1, i));
    frame2 = rgb2gray(read(vid2, i));

    mask1 = step(fg1, frame1);
    mask2 = step(fg2, frame2);

    % Keep top 2 largest blobs (2 birds)
    mask1 = bwareafilt(mask1, 2);
    mask2 = bwareafilt(mask2, 2);

    props1 = regionprops(mask1, 'Centroid');
    props2 = regionprops(mask2, 'Centroid');

    if length(props1) == 2 && length(props2) == 2
        % Sort by X coordinate (or Y) to maintain consistent order
        centroids1 = sortrows(reshape([props1.Centroid], 2, 2));
        centroids2 = sortrows(reshape([props2.Centroid], 2, 2));

        % Append points for each bird
        points1_bird1(end+1, :) = centroids1(1, :);
        points2_bird1(end+1, :) = centroids2(1, :);

        points1_bird2(end+1, :) = centroids1(2, :);
        points2_bird2(end+1, :) = centroids2(2, :);
    end
end

%% Triangulate to 3D world points
world3D_bird1 = triangulate(points1_bird1, points2_bird1, stereoParams);
world3D_bird2 = triangulate(points1_bird2, points2_bird2, stereoParams);

%% Plot 3D trajectory of two birds
figure;

plot3(world3D_bird1(:,2), world3D_bird1(:,1), world3D_bird1(:,3), 'b-', 'LineWidth', 2); hold on;
plot3(world3D_bird2(:,2), world3D_bird2(:,1), world3D_bird2(:,3), 'r-', 'LineWidth', 2); 

xlabel('Y (mm)', 'Color', 'k');
ylabel('X (mm)', 'Color', 'k');
zlabel('Z (mm)', 'Color', 'k');
title('🌀 3D Trajectories of Two Birds (Tunnel View)', 'Color', 'k');

set(gca, 'Color', 'w', 'XColor', 'k', 'YColor', 'k', 'ZColor', 'k');
set(gcf, 'Color', 'w');
grid on;

legend('Bird 1', 'Bird 2', 'TextColor', 'black');

view([0 0]);              
camorbit(45, 10);         
daspect([1 1 4]);         

xlim([min([world3D_bird1(:,2); world3D_bird2(:,2)]), max([world3D_bird1(:,2); world3D_bird2(:,2)])]);
ylim([min([world3D_bird1(:,1); world3D_bird2(:,1)]), max([world3D_bird1(:,1); world3D_bird2(:,1)])]);
zlim([min([world3D_bird1(:,3); world3D_bird2(:,3)]), max([world3D_bird1(:,3); world3D_bird2(:,3)])]);

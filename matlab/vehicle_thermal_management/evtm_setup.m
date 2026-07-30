function projectDir = evtm_setup()
%EVTM_SETUP Add this package to the MATLAB path and validate dependencies.

projectDir = fileparts(mfilename('fullpath'));
addpath(projectDir, '-begin');

requiredFiles = {
    'ElectricVehicleThermalManagement_XM_cooling.slx'
    'ElectricVehicleThermalManagement_XM_heating.slx'
    'ElectricVehicleThermalManagementVehicleSpeed.mat'
    'ElectricVehicleThermalManagementParameters.m'
    };

isPresent = cellfun(@(name) isfile(fullfile(projectDir, name)), requiredFiles);
if any(~isPresent)
    error('EVTM:MissingFiles', ...
        'Missing required package files: %s', strjoin(requiredFiles(~isPresent), ', '));
end

requiredProducts = {'Simulink', 'Simscape', 'Simscape Fluids'};
installedProducts = {ver().Name};
isInstalled = ismember(requiredProducts, installedProducts);
if any(~isInstalled)
    error('EVTM:MissingProducts', ...
        'Missing required MathWorks products: %s', ...
        strjoin(requiredProducts(~isInstalled), ', '));
end

rehash;
fprintf('EV thermal-management package is ready: %s\n', projectDir);
end

# ImageGuard 4 for Windows

1. Close the old ImageGuard console and browser tab. In File Explorer, right-click the new ZIP, choose **Extract All**, and use a fresh folder such as `D:\ImageGuard4`. Keep the previous installation separate.
2. Double-click **Start_IMAGEGUARD.cmd**. The initial setup needs an internet connection and 64-bit Python 3.11 or 3.12. If neither is detected, it tries to install Python 3.11 for your Windows account with WinGet. The dependencies are installed into a private .imageguard-env folder. Keep the console open.
3. Look for **ImageGuard 4** at the top of the newly opened browser tab. The port is chosen automatically and can change between launches. If the version number is missing, close that tab and use the address printed by the new console.
4. Choose, paste or drop one JPG, PNG or WebP image. Upload the original image whenever possible. If you are testing the picnic example, select the actual photo file, not a screenshot of the entire desktop.
5. Use **Save report** for a local JSON result. Press Ctrl+C in the console to stop the server. The same launcher works offline after setup.

The trained weights are included. No dataset download, API key, CUDA or YAML package is required. The desktop setup uses the CPU, including on systems with AMD graphics. The startup self-test checks the model and saves a local PC_Compatibility.json with the available Windows hardware details. Photos are processed locally. The application does not maintain an upload history.

If the first install stops, check the last line in the console. If WinGet or the Python launcher is missing, install 64-bit Python 3.11 or 3.12 from python.org and relaunch. If you moved the installation after creating its environment, rename its .imageguard-env directory and run the launcher again. Keep the models and results folders together. The server verifies the checkpoint against the evaluation record before starting.

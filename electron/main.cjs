const { app, BrowserWindow, session } = require("electron");
const path = require("path");
const fs = require("fs");

let mainWindow;

const ROOT = path.join(__dirname, "..");
const APP_DIST = path.join(ROOT, "app-dist");

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1440,
    height: 950,
    minWidth: 1100,
    minHeight: 700,
    show: false,
    backgroundColor: "#0b1220",

    webPreferences: {
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: false
    }
  });

  const indexPath = path.join(APP_DIST, "index.html");

  console.log("=====================================");
  console.log("SignAI Desktop");
  console.log("=====================================");
  console.log("APP_DIST:", APP_DIST);
  console.log("INDEX:", indexPath);
  console.log("INDEX EXISTS:", fs.existsSync(indexPath));
  console.log(
    "MODEL EXISTS:",
    fs.existsSync(
      path.join(APP_DIST, "models", "hand_landmarker.task")
    )
  );
  console.log("=====================================");

  /*
   * Electron file:// does not handle root-relative URLs such as:
   *
   * /assets/...
   * /models/...
   * /images/...
   *
   * The Vite build now uses ./ relative URLs, so most resources
   * work automatically.
   *
   * This handler also safely redirects any remaining root-relative
   * application resources into app-dist.
   */
  session.defaultSession.webRequest.onBeforeRequest(
    {
      urls: [
        "file:///assets/*",
        "file:///models/*",
        "file:///images/*",
        "file:///signs/*",
        "file:///icons/*",
        "file:///favicon.svg",
        "file:///manifest.webmanifest"
      ]
    },
    (details, callback) => {
      try {
        const url = new URL(details.url);

        const relativePath = decodeURIComponent(url.pathname)
          .replace(/^\/+/, "");

        const target = path.normalize(
          path.join(APP_DIST, relativePath)
        );

        if (
          target === APP_DIST ||
          target.startsWith(APP_DIST + path.sep)
        ) {
          if (fs.existsSync(target)) {
            callback({
              redirectURL:
                "file://" + target.replace(/\\/g, "/")
            });
            return;
          }
        }

        console.error("Asset not found:", target);
        callback({});
      } catch (error) {
        console.error("Asset redirect error:", error);
        callback({});
      }
    }
  );

  mainWindow.loadFile(indexPath);

  mainWindow.webContents.on("did-finish-load", () => {
    console.log("SIGNAL: SignAI renderer loaded successfully.");
    mainWindow.show();
  });

  mainWindow.webContents.on(
    "did-fail-load",
    (_event, errorCode, errorDescription, validatedURL) => {
      console.error("=====================================");
      console.error("SIGNAL: RENDERER LOAD FAILED");
      console.error("Error code:", errorCode);
      console.error("Description:", errorDescription);
      console.error("URL:", validatedURL);
      console.error("=====================================");

      mainWindow.show();
    }
  );

  mainWindow.webContents.on(
    "console-message",
    (_event, level, message, line, sourceId) => {
      console.log(
        `[SignAI JS] ${message} | ${sourceId}:${line}`
      );
    }
  );

  mainWindow.on("closed", () => {
    mainWindow = null;
  });
}

app.whenReady().then(() => {
  session.defaultSession.setPermissionRequestHandler(
    (_webContents, permission, callback) => {
      if (
        permission === "media" ||
        permission === "camera" ||
        permission === "microphone"
      ) {
        callback(true);
      } else {
        callback(false);
      }
    }
  );

  createWindow();

  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      createWindow();
    }
  });
});

app.on("window-all-closed", () => {
  if (process.platform !== "darwin") {
    app.quit();
  }
});
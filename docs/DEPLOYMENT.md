# Deployment

The build is plain static files. It needs HTTPS (Safari blocks the camera without it) and no server code.

## GitHub Pages

`.github/workflows/deploy.yml` tests, builds and deploys every change to `main`.

1. In the repository, open **Settings**, then **Pages**. Under **Build and deployment**, set **Source** to **GitHub Actions**.
2. Merge the pull request into `main`.
3. Open the **Actions** tab and wait for **Test and deploy** to turn green. The address is shown on the run, normally `https://<owner>.github.io/<repository>/`.

If the first run failed because Pages was not switched on yet, open it and choose **Re-run jobs**.

To roll back, revert the merge; the workflow then redeploys the earlier version. Phones that already opened the app can keep a cached copy; remove it in Safari's website data settings.

## Install on the iPhone

1. Open the address **in Safari** and allow the camera.
2. Tap **Share**, then **Add to Home Screen**. This gives a full-screen app; iPhone Safari has no other full-screen mode for web pages.
3. Open it once while online with the camera running, so the detector is saved for offline use.
4. From the second launch the WebAssembly detector can use several threads.

Mount the phone and set everything up while parked.

## Other hosts

Run `npm ci && npm run build` and upload `dist/`. Any path works. The largest file is 28.7 MB, which is over the 25 MB limit of some free hosts, including Cloudflare Pages.

If the host serves only common web file types, use `npm run build:json` and upload `dist-json/`. It ships models as JSON and has no service worker, so no offline use or installation.

## Changing a model

Phones cache models by name. After replacing a file in `public/models/`, change `CACHE` in `public/sw.js`.

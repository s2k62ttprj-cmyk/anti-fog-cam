# ClearVision AI

A phone camera instrument that reduces fog and haze in the live picture and boxes the vehicles, people, cyclists and animals its model can identify. It runs in iPhone Safari, entirely on the phone.

> Experimental visual-assistance technology. Not a certified driving safety system. Do not rely on enhanced images or AI detections for driving decisions.

It brings out faint detail the camera recorded. It cannot see through fog that hides the scene completely, and in testing it still missed about half of the labelled objects in foggy photos. Set it up and mount it while parked, and use it only where that is legal.

**Status:** tested in desktop Chromium and on 1,298 labelled fog and rain photos. **Not yet tested on a real iPhone.**

## Run it

```
npm ci
npm run dev      # development
npm test
npm run build    # static site in dist/
```

A phone needs HTTPS for the camera: see [deployment](docs/DEPLOYMENT.md).

## Documents

- [Architecture and trade-offs](docs/ARCHITECTURE.md)
- [Testing report](docs/TESTING.md), including what is not done
- [Performance report](docs/PERFORMANCE.md)
- [Deployment and installing on an iPhone](docs/DEPLOYMENT.md)
- [Attribution and licences](docs/LICENSES.md)

// The model, shipped inside the app bundle as an install-time asset pack: Google Play installs it
// with the app (no download code, no INTERNET permission), and a sideloaded bundle carries it too.
// Its files are not in git: `gradlew copyModel` copies them in from mobile/out (see README).
plugins { id("com.android.asset-pack") }

assetPack {
    packName.set("model_pack")
    dynamicDelivery { deliveryType.set("install-time") }
}

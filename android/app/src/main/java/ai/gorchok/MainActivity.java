package ai.gorchok;

import android.app.Activity;
import android.os.Bundle;
import android.webkit.WebView;

public class MainActivity extends Activity {
    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        WebView web = new WebView(this);
        web.setFitsSystemWindows(true);
        web.setBackgroundColor(0xFF0E0F13);
        getWindow().getDecorView().setBackgroundColor(0xFF0E0F13);
        getWindow().setStatusBarColor(0xFF0E0F13);
        getWindow().setNavigationBarColor(0xFF0E0F13);
        web.getSettings().setDomStorageEnabled(true);
        web.getSettings().setJavaScriptEnabled(true);
        web.loadUrl("file:///android_asset/index.html");
        setContentView(web);
    }
}

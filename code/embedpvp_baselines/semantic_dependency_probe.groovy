@Grab(group='com.github.sharispe', module='slib-sml', version='0.9.1')
@Grab(group='net.sourceforge.owlapi', module='owlapi-api', version='4.2.5')
@Grab(group='net.sourceforge.owlapi', module='owlapi-apibinding', version='4.2.5')
@Grab(group='net.sourceforge.owlapi', module='owlapi-impl', version='4.2.5')
@Grab(group='ch.qos.logback', module='logback-classic', version='1.2.3')
@Grab(group='org.slf4j', module='slf4j-api', version='1.7.30')
@Grab(group='org.codehaus.gpars', module='gpars', version='1.1.0')
@Grab('me.tongfei:progressbar:0.9.3')

import groovy.json.JsonOutput
import groovy.grape.Grape

def names = ['slib.sml.sm.core.engine.SM_Engine', 'org.semanticweb.owlapi.apibinding.OWLManager', 'groovyx.gpars.GParsPool', 'me.tongfei.progressbar.ProgressBar', 'org.slf4j.LoggerFactory', 'ch.qos.logback.classic.Logger']
def classes = names.collect { this.class.classLoader.loadClass(it).name }
def engine = Grape.getInstance()
println(JsonOutput.toJson([resolved: true, classes: classes, autoDownload: System.getProperty('groovy.grape.autoDownload'), userHome: System.getProperty('user.home'), grapeCache: engine.getGrapeCacheDir().canonicalPath, cachedIvyPatterns: engine.settings.getResolver('cachedGrapes').ivyPatterns, cachedArtifactPatterns: engine.settings.getResolver('cachedGrapes').artifactPatterns, ontologyLoaded: false, scoresComputed: false]))

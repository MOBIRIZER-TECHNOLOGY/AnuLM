package ai.anulm.mobile

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** Hinglish: spotting Roman Hindi, and showing Hindi text the way it is typed in Latin letters. */
class RomanTest {
    @Test fun spotsRomanHindi() {
        for (q in listOf("kal 6 baje alarm laga do", "torch band karo", "mummy ko message bhejo ki main late hoon",
                "awaaz kam karo", "kitne baje hain", "notes dikhao"))
            assertTrue(q, Roman.isHinglish(q))
        for (q in listOf("set an alarm for 6", "What is Aadhaar?", "rubber band", "call mom", "कल 6 बजे अलार्म", "do it"))
            assertFalse(q, Roman.isHinglish(q))
    }

    @Test fun romanizesCasually() {
        val cases = mapOf(
            "कल" to "kal", "सुबह" to "subah", "करना" to "karna", "समझना" to "samajhna", "सकते" to "sakte",
            "बजे" to "baje", "याद दिलाना" to "yaad dilana", "रद्द" to "radd", "ज़्यादा" to "zyada", "बंद" to "band",
            "चालू" to "chalu", "समय" to "samay", "आप" to "aap", "काम" to "kaam", "तीन" to "teen", "बदल" to "badal",
            "हिसाब" to "hisaab", "वहीं" to "vahin", "आवाज़ कम" to "avaaz kam",
            "अलार्म सुबह 6:00 बजे" to "alarm subah 6:00 baje", "टॉर्च चालू" to "torch chalu",
            "घड़ी ऐप खुलेगा · वहीं बदल या हटा सकते हैं" to "ghadi app khulega · vahin badal ya hata sakte hain",
            "हाँ।" to "haan.", "English stays" to "English stays",
        )
        for ((hi, want) in cases) assertEquals(hi, want, Roman.roman(hi))
    }
}

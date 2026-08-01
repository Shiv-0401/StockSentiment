/**
 * Landing page interactions: clicking an example ticker chip fills the
 * ticker field, default date range is pre-filled to the last 30 days,
 * and a full-screen overlay shows while the pipeline runs (scraping +
 * sentiment + price fetch can take a few seconds).
 */
(function () {
    var tickerInput = document.getElementById("ticker");
    var startInput = document.getElementById("start_date");
    var endInput = document.getElementById("end_date");

    document.querySelectorAll(".ticker-chip").forEach(function (chip) {
        chip.addEventListener("click", function () {
            tickerInput.value = chip.dataset.ticker;
            tickerInput.focus();
        });
    });

    function isoDate(date) {
        return date.toISOString().slice(0, 10);
    }

    if (startInput && endInput && !startInput.value && !endInput.value) {
        var today = new Date();
        var monthAgo = new Date();
        monthAgo.setDate(today.getDate() - 30);
        endInput.value = isoDate(today);
        startInput.value = isoDate(monthAgo);
    }

    var form = document.getElementById("analyze-form");
    var overlay = document.getElementById("loading-overlay");
    if (form && overlay) {
        form.addEventListener("submit", function () {
            overlay.classList.remove("d-none");
        });
        window.addEventListener("pageshow", function (event) {
            if (event.persisted) {
                overlay.classList.add("d-none");
            }
        });
    }
})();

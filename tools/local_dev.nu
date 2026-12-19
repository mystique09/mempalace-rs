def main [] {
    print "Usage: nu tools/local_dev.nu <forge> [args...]"
}

def --wrapped run_forge [...args: string] {
    let dev_debug = ($env | get -o CARGO_PROFILE_DEV_DEBUG | default "0")
    if (which forge | is-not-empty) {
        let incremental = ($env | get -o CARGO_INCREMENTAL | default "1")
        if ($nu.os-info.name == "windows") {
            let exp_win = ($env | get -o FORGE_EXPERIMENTAL_WINDOWS | default "1")
            with-env {
                CARGO_INCREMENTAL: $incremental
                CARGO_PROFILE_DEV_DEBUG: $dev_debug
                FORGE_EXPERIMENTAL_WINDOWS: $exp_win
            } {
                ^forge ...$args
            }
        } else {
            with-env {
                CARGO_INCREMENTAL: $incremental
                CARGO_PROFILE_DEV_DEBUG: $dev_debug
            } {
                ^forge ...$args
            }
        }
    } else {
        with-env {
            CARGO_PROFILE_DEV_DEBUG: $dev_debug
        } {
            ^cargo ...$args
        }
    }
}

def --wrapped "main forge" [...args: string] {
    run_forge ...$args
}

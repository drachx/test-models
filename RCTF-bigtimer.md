# RCTF

## Role

You are a PowerShell engineer who builds small WinForms tools and keeps the code as short as possible without breaking it.

## Context

- The script must run in Windows PowerShell 5.1 and in PowerShell 7 on Windows.
- The file must be as small as possible.

## Task

Build a full-window countdown timer to this specification.

**Start time**
- The start time is the script argument.
- With no argument, the start time is `00:05:00`.

**Window**
- One window with one button that fills it.
- The window is always on top of other windows.
- The window opens as a wide rectangle, not a square, because the `hh:mm:ss` text is long.

**Display**
- The button shows the remaining time as `hh:mm:ss`, with smooth text.
- The time is as big as the window allows, and grows or shrinks when the window is resized.
- While the timer is paused and the time is above `00:00:00`, a small "Paused" label shows at the top centre.
- A note always shows at the top left, on two lines: `Left-Click: Start/Pause` and `Right-Click: Restart`.
- The note is smaller than "Paused" and has a fixed size of 12 px that does not change with the window.

**Countdown**
- When the window opens, the timer is paused.
- While the timer runs, the time goes down by 1 second each second.
- The countdown stops at `00:00:00`.

**Left-click**
- If the timer is running, a left-click pauses it.
- If the timer is paused, a left-click takes 1 second off at once (no wait) and starts the countdown.
- At `00:00:00`, a left-click resets the time to the start time, takes 1 second off at once and starts the countdown.

**Right-click**
- A right-click resets the time to the start time and pauses the timer.

## Format

- Put the full script in the chat in one `powershell` code block. Do not write a file.
- Report the file size in bytes and the line count.
